import time
import torch
import asyncio
from typing import Dict, Any, List, AsyncGenerator, Optional
from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache
from app.core.memory_manager import VirtualMemoryManager
from app.core.model_manager import model_manager
from app.core.vakv import VAKVCache, VAKVConfig


def _cache_stats(cache, mode: str) -> Dict[str, Any]:
    """Measured cache statistics in the dashboard's MemoryStats shape."""
    mb = 2 ** 20
    gpu_alloc = torch.cuda.memory_allocated() / mb if torch.cuda.is_available() else 0.0
    gpu_max = torch.cuda.get_device_properties(0).total_memory / mb if torch.cuda.is_available() else 0.0
    if isinstance(cache, VAKVCache):
        tb = cache.tier_bytes()
        st = cache.stats
        n_blocks = sum(l.n_blocks for l in cache.layers)
        hot = sum(1 for l in cache.layers for t in l.tier if t == 0)
        warm = sum(1 for l in cache.layers for t in l.tier if t == 1)
        cold = n_blocks - hot - warm
        hits, misses = st.hits_hot, st.hits_warm + st.hits_cold
        return dict(policy="VAKV", total_blocks_allocated=n_blocks, gpu_blocks_used=hot, gpu_blocks_max=0,
                    host_blocks_used=warm, host_blocks_max=0, nvme_blocks_used=cold, nvme_blocks_max=0,
                    gpu_vram_used_mb=round((tb["hot"] + tb["tail"] + tb["meta"]) / mb, 2), gpu_vram_max_mb=round(gpu_max, 2),
                    host_ram_used_mb=round(tb["warm"] / mb, 2), nvme_disk_used_mb=round(tb["cold"] / mb, 2),
                    cache_hit_count=hits, cache_miss_count=misses, hit_rate=round(100 * st.hit_ratio(), 2),
                    page_swaps=st.promotions + st.demotions, swap_latency_ms=round(1000 * st.rebalance_time_s, 3),
                    fragmentation_ratio=0.0, oom_event_count=0, total_gpu_allocated_mb=round(gpu_alloc, 2))
    kv = 0
    for layer in getattr(cache, "layers", []):
        if getattr(layer, "keys", None) is not None and layer.keys.numel():
            kv += layer.keys.numel() * layer.keys.element_size() * 2
    return dict(policy="BASELINE", total_blocks_allocated=0, gpu_blocks_used=0, gpu_blocks_max=0, host_blocks_used=0,
                host_blocks_max=0, nvme_blocks_used=0, nvme_blocks_max=0, gpu_vram_used_mb=round(kv / mb, 2),
                gpu_vram_max_mb=round(gpu_max, 2), host_ram_used_mb=0.0, nvme_disk_used_mb=0.0, cache_hit_count=0,
                cache_miss_count=0, hit_rate=100.0, page_swaps=0, swap_latency_ms=0.0, fragmentation_ratio=0.0,
                oom_event_count=0, total_gpu_allocated_mb=round(gpu_alloc, 2))

class LLMAgentEngine:
    """
    Real HuggingFace PyTorch LLM Inference Engine integrated with VAKV Virtual Memory Manager.
    Executes physical model.forward() passes, captures actual past_key_values tuples,
    and streams tokens directly from transformer decoding. Zero simulation.
    """
    def __init__(self, memory_manager: VirtualMemoryManager, model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"):
        self.memory_manager = memory_manager
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self._loaded_model_id = None

    def _ensure_model_loaded(self, model_id_or_name: str):
        target_model = model_id_or_name or "Qwen/Qwen2.5-0.5B-Instruct"
        # Map user display names to real HuggingFace model repo identifiers
        hf_map = {
            "Llama 3.2 1B Instruct": "meta-llama/Llama-3.2-1B-Instruct",
            "Llama 3.2 3B Instruct": "meta-llama/Llama-3.2-3B-Instruct",
            "Qwen2.5 1.5B Instruct": "Qwen/Qwen2.5-1.5B-Instruct",
            "Qwen2.5 3B Instruct": "Qwen/Qwen2.5-3B-Instruct",
            "Phi-3.5 Mini": "microsoft/Phi-3.5-mini-instruct",
            "Mistral 7B Instruct v0.3": "mistralai/Mistral-7B-Instruct-v0.3"
        }
        repo_id = hf_map.get(target_model, target_model)
        if repo_id not in hf_map.values() and not repo_id.startswith(("Qwen/", "meta-llama/", "microsoft/", "mistralai/")):
            repo_id = "Qwen/Qwen2.5-0.5B-Instruct"

        if self.model is None or self._loaded_model_id != repo_id:
            print(f"[VAKV REAL ENGINE] Loading real HuggingFace model & tokenizer: {repo_id}")
            self.tokenizer = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                repo_id,
                dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                attn_implementation="sdpa",
                device_map="cuda" if torch.cuda.is_available() else "cpu",
                trust_remote_code=True
            )
            self.model.eval()
            self._loaded_model_id = repo_id

    def set_active_model(self, model_id_or_name: str):
        self.model_name = model_id_or_name

    async def stream_inference(
        self,
        session_id: str,
        prompt: str,
        max_new_tokens: int = 64,
        system_prompt: str = "You are an autonomous AI research agent.",
        temperature: float = 0.7,
        execution_mode: str = "VAKV"
    ) -> AsyncGenerator[Dict[str, Any], None]:
        t_start = time.perf_counter()

        mode_upper = execution_mode.upper()
        if mode_upper in ["BASELINE", "MODE_A", "STANDARD"]:
            self.memory_manager.policy = "UNPAGED"
        else:
            self.memory_manager.policy = "AMVM"

        active_meta = model_manager.get_active_model()
        active_model_name = active_meta.name if active_meta else self.model_name
        self._ensure_model_loaded(active_model_name)

        msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}]
        try:
            full_prompt = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            full_prompt = system_prompt + "\n\n" + prompt + "\n"
        input_ids = self.tokenizer.encode(full_prompt, return_tensors="pt").to(self.model.device)
        prompt_tokens = input_ids.shape[-1]

        # Baseline: plain DynamicCache. VAKV: block-tiered VAKVCache (lossless mode by default).
        if self.memory_manager.policy == "UNPAGED":
            cache = DynamicCache(config=self.model.config)
        else:
            cache = VAKVCache(self.model, VAKVConfig(mode="lossless", hot_tokens=1024))

        def _sync():
            if torch.cuda.is_available():
                torch.cuda.synchronize()

        # Step 1: chunked prefill
        with torch.no_grad():
            outputs = None
            for s0 in range(0, prompt_tokens, 1024):
                outputs = self.model(input_ids=input_ids[:, s0:s0 + 1024], past_key_values=cache,
                                     use_cache=True, logits_to_keep=1)
        _sync()
        ttft_ms = (time.perf_counter() - t_start) * 1000.0

        yield {
            "type": "prefill_complete",
            "session_id": session_id,
            "execution_mode": mode_upper,
            "model_name": active_model_name,
            "prompt_tokens": prompt_tokens,
            "ttft_ms": round(ttft_ms, 3),
            "memory_stats": _cache_stats(cache, mode_upper),
        }

        # Step 2: greedy decode; the cache gathers offloaded blocks per layer just in time
        next_token_id = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
        generated_tokens = 0
        tpot_samples = []
        for step in range(max_new_tokens):
            t_step_start = time.perf_counter()
            with torch.no_grad():
                step_outputs = self.model(input_ids=next_token_id, past_key_values=cache, use_cache=True)
            next_token_id = torch.argmax(step_outputs.logits[:, -1, :], dim=-1, keepdim=True)
            _sync()
            token_text = self.tokenizer.decode(next_token_id[0], skip_special_tokens=True)
            tok_time_ms = (time.perf_counter() - t_step_start) * 1000.0
            tpot_samples.append(tok_time_ms)
            generated_tokens += 1
            yield {
                "type": "token",
                "text": token_text,
                "token_index": generated_tokens,
                "tpot_ms": round(tok_time_ms, 3),
                "memory_stats": _cache_stats(cache, mode_upper),
            }
            if next_token_id.item() == self.tokenizer.eos_token_id:
                break
            await asyncio.sleep(0.001)
        final_stats = _cache_stats(cache, mode_upper)
        if hasattr(cache, "close"):
            cache.close()

        t_total_end = time.perf_counter()
        total_time_s = max(0.001, t_total_end - t_start)
        avg_tpot_ms = sum(tpot_samples) / len(tpot_samples) if tpot_samples else 0.0
        throughput = generated_tokens / total_time_s

        yield {
            "type": "generation_complete",
            "session_id": session_id,
            "execution_mode": mode_upper,
            "model_name": active_model_name,
            "total_tokens": prompt_tokens + generated_tokens,
            "generated_tokens": generated_tokens,
            "total_time_s": round(total_time_s, 4),
            "ttft_ms": round(ttft_ms, 3),
            "avg_tpot_ms": round(avg_tpot_ms, 3),
            "throughput_tps": round(throughput, 2),
            "final_memory_stats": final_stats
        }
