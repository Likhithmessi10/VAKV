import time
import torch
import asyncio
from typing import Dict, Any, List, AsyncGenerator, Optional
from transformers import AutoTokenizer, AutoModelForCausalLM
from app.core.memory_manager import VirtualMemoryManager
from app.core.model_manager import model_manager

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
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else "cpu",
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

        full_prompt = f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        input_ids = self.tokenizer.encode(full_prompt, return_tensors="pt")
        if torch.cuda.is_available():
            input_ids = input_ids.to("cuda")

        prompt_tokens = input_ids.shape[-1]
        device = input_ids.device

        # Step 1: Execute Real Transformer Prefill Pass Model.forward()
        t_prefill_start = time.perf_counter()
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, use_cache=True)

        t_prefill_end = time.perf_counter()
        ttft_ms = (t_prefill_end - t_start) * 1000.0

        # Extract & register real past_key_values with VAKV Virtual Memory Manager
        real_past_kv = outputs.past_key_values
        self.memory_manager.register_huggingface_past_key_values(
            session_id=session_id,
            past_key_values=real_past_kv,
            is_prefix=False
        )

        num_layers = len(real_past_kv) if real_past_kv else 0

        yield {
            "type": "prefill_complete",
            "session_id": session_id,
            "execution_mode": mode_upper,
            "model_name": active_model_name,
            "prompt_tokens": prompt_tokens,
            "ttft_ms": round(ttft_ms, 3),
            "memory_stats": self.memory_manager.get_stats().model_dump()
        }

        # Step 2: Autoregressive Real Token Decode Loop consuming VAKV managed KV Tensors
        next_token_id = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
        generated_tokens = 0
        tpot_samples = []

        for step in range(max_new_tokens):
            t_step_start = time.perf_counter()

            # Reconstruct exact past_key_values from VAKV virtual memory tiers
            current_past_kv = self.memory_manager.reconstruct_past_key_values(session_id, num_layers=num_layers)

            # Execute real Transformer Decode Forward Pass with VAKV KV Tensors
            with torch.no_grad():
                step_outputs = self.model(
                    input_ids=next_token_id,
                    past_key_values=current_past_kv,
                    use_cache=True
                )

            # Update VAKV with new past_key_values appended by decoder step
            self.memory_manager.register_huggingface_past_key_values(
                session_id=session_id,
                past_key_values=step_outputs.past_key_values,
                is_prefix=False
            )

            next_token_id = torch.argmax(step_outputs.logits[:, -1, :], dim=-1, keepdim=True)
            token_text = self.tokenizer.decode(next_token_id[0], skip_special_tokens=True)

            t_step_end = time.perf_counter()
            tok_time_ms = (t_step_end - t_step_start) * 1000.0
            tpot_samples.append(tok_time_ms)
            generated_tokens += 1

            yield {
                "type": "token",
                "text": token_text,
                "token_index": generated_tokens,
                "tpot_ms": round(tok_time_ms, 3),
                "memory_stats": self.memory_manager.get_stats().model_dump()
            }

            if next_token_id.item() == self.tokenizer.eos_token_id:
                break

            await asyncio.sleep(0.001)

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
            "final_memory_stats": self.memory_manager.get_stats().model_dump()
        }
