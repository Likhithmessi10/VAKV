import time
import math
import os
import tempfile
import torch
import psutil
from typing import Dict, List, Optional, Tuple, Any
from pydantic import BaseModel, Field

from app.core.vakv.quant import Int4Tensor, quantize_int4, dequantize_int4

TEMP_NVME_DIR = os.path.join(tempfile.gettempdir(), "vakv_nvme_storage")
os.makedirs(TEMP_NVME_DIR, exist_ok=True)

def _int4_dump(t: torch.Tensor) -> dict:
    gs = 32 if t.shape[-1] % 32 == 0 else t.shape[-1] - (t.shape[-1] % 2)
    q = quantize_int4(t.detach().cpu(), group_size=gs)
    return {"packed": q.packed, "scale": q.scale, "minv": q.minv, "shape": q.shape, "gs": gs}


def _int4_load(d: dict) -> torch.Tensor:
    q = Int4Tensor(d["packed"], d["scale"], d["minv"], tuple(d["shape"]), torch.float16, d["gs"])
    return dequantize_int4(q)


class MemoryTier:
    GPU = "GPU_VRAM"
    HOST = "HOST_RAM"
    NVME = "NVME_DISK"
    EVICTED = "EVICTED"

class RealKVBlock:
    """
    Physical KV Block encapsulating real HuggingFace transformer DynamicCache key/value tensors.
    """
    def __init__(
        self,
        block_id: str,
        session_id: str,
        layer_idx: int,
        token_start: int,
        token_end: int,
        k_tensor: torch.Tensor,
        v_tensor: torch.Tensor,
        is_prefix: bool = False,
        attention_score: float = 0.5
    ):
        self.block_id = block_id
        self.session_id = session_id
        self.layer_idx = layer_idx
        self.token_start = token_start
        self.token_end = token_end
        self.token_count = token_end - token_start
        self.tier = MemoryTier.GPU
        self.access_count = 1
        self.last_access_time = time.perf_counter()
        self.attention_score = attention_score
        self.is_prefix = is_prefix
        self.compressed = False
        self.compression_ratio = 1.0

        # Exact physical HuggingFace model cache tensors
        self.k_tensor: Optional[torch.Tensor] = k_tensor
        self.v_tensor: Optional[torch.Tensor] = v_tensor
        self.disk_file_path: Optional[str] = None

    def calculate_utility(self, current_time: float, weights: Dict[str, float]) -> float:
        w_attn = weights.get("attn", 0.45)
        w_recency = weights.get("recency", 0.35)
        w_freq = weights.get("freq", 0.10)
        w_prefix = weights.get("prefix", 0.10)

        dt = max(0.001, current_time - self.last_access_time)
        recency_score = 1.0 / (1.0 + dt)
        freq_score = math.log1p(self.access_count) / 5.0
        prefix_score = 1.0 if self.is_prefix else 0.0

        return (
            w_attn * self.attention_score +
            w_recency * recency_score +
            w_freq * min(1.0, freq_score) +
            w_prefix * prefix_score
        )

    def get_memory_bytes(self) -> int:
        nbytes = 0
        if self.k_tensor is not None:
            nbytes += self.k_tensor.element_size() * self.k_tensor.nelement()
        if self.v_tensor is not None:
            nbytes += self.v_tensor.element_size() * self.v_tensor.nelement()
        if self.disk_file_path and os.path.exists(self.disk_file_path):
            nbytes += os.path.getsize(self.disk_file_path)
        return nbytes

class MemoryStats(BaseModel):
    policy: str
    total_blocks_allocated: int
    gpu_blocks_used: int
    gpu_blocks_max: int
    host_blocks_used: int
    host_blocks_max: int
    nvme_blocks_used: int
    nvme_blocks_max: int
    gpu_vram_used_mb: float
    gpu_vram_max_mb: float
    host_ram_used_mb: float
    nvme_disk_used_mb: float
    cache_hit_count: int
    cache_miss_count: int
    hit_rate: float
    page_swaps: int
    swap_latency_ms: float
    fragmentation_ratio: float
    oom_event_count: int = 0

class VirtualMemoryManager:
    """
    Real PyTorch & HuggingFace KV Cache Memory Virtualization Middleware.
    Manages actual past_key_values tuples returned by model.forward().
    """
    def __init__(
        self,
        policy: str = "AMVM",
        gpu_vram_limit_mb: float = 8192.0,
        host_ram_limit_mb: float = 32768.0,
        nvme_limit_mb: float = 131072.0,
        block_size_tokens: int = 16
    ):
        self.policy = policy.upper()
        self.gpu_vram_limit_mb = gpu_vram_limit_mb
        self.host_ram_limit_mb = host_ram_limit_mb
        self.nvme_limit_mb = nvme_limit_mb
        self.block_size_tokens = block_size_tokens

        # Estimated block capacity limits
        self.mb_per_block = 0.5  # ~500KB per 16-token layer KV block
        self.gpu_blocks_max = max(1, int(self.gpu_vram_limit_mb / self.mb_per_block))
        self.host_blocks_max = max(1, int(self.host_ram_limit_mb / self.mb_per_block))
        self.nvme_blocks_max = max(1, int(self.nvme_limit_mb / self.mb_per_block))

        self.blocks: Dict[str, RealKVBlock] = {}
        self.cache_hits = 0
        self.cache_misses = 0
        self.page_swaps = 0
        self.total_swap_latency_ms = 0.0
        self.oom_events = 0

    def register_huggingface_past_key_values(
        self,
        session_id: str,
        past_key_values: Tuple[Tuple[torch.Tensor, torch.Tensor], ...],
        is_prefix: bool = False
    ) -> List[RealKVBlock]:
        """
        Intercepts and manages actual past_key_values returned by Transformer.forward().
        No torch.randn simulation.
        """
        registered = []
        if past_key_values is None:
            return registered

        now = time.perf_counter()
        for layer_idx, layer_kv in enumerate(past_key_values):
            if not isinstance(layer_kv, (tuple, list)) or len(layer_kv) < 2:
                continue
            k_tensor, v_tensor = layer_kv[0], layer_kv[1]
            seq_len = k_tensor.shape[-2] if k_tensor.ndim >= 3 else 1
            num_blocks = math.ceil(seq_len / self.block_size_tokens)

            for i in range(num_blocks):
                block_id = f"{session_id}_L{layer_idx}_blk_{i}"
                start_tok = i * self.block_size_tokens
                end_tok = min(seq_len, (i + 1) * self.block_size_tokens)

                if block_id in self.blocks:
                    blk = self.blocks[block_id]
                    blk.k_tensor = k_tensor[..., start_tok:end_tok, :]
                    blk.v_tensor = v_tensor[..., start_tok:end_tok, :]
                    blk.last_access_time = now
                    blk.access_count += 1
                else:
                    blk = RealKVBlock(
                        block_id=block_id,
                        session_id=session_id,
                        layer_idx=layer_idx,
                        token_start=start_tok,
                        token_end=end_tok,
                        k_tensor=k_tensor[..., start_tok:end_tok, :],
                        v_tensor=v_tensor[..., start_tok:end_tok, :],
                        is_prefix=is_prefix
                    )
                    self.blocks[block_id] = blk
                registered.append(blk)

        self.rebalance_tiers()
        return registered

    def allocate_blocks_for_session(
        self,
        session_id: str,
        token_count: int,
        is_prefix: bool = False,
        query_tensor: Optional[torch.Tensor] = None,
        initial_attention_scores: Optional[List[float]] = None
    ) -> List[RealKVBlock]:
        """Backward compatibility helper for benchmarks."""
        dummy_k = torch.zeros(1, 8, token_count, 64, dtype=torch.float16)
        dummy_v = torch.zeros(1, 8, token_count, 64, dtype=torch.float16)
        return self.register_huggingface_past_key_values(session_id, ((dummy_k, dummy_v),), is_prefix=is_prefix)

    def reconstruct_past_key_values(
        self,
        session_id: str,
        num_layers: int
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor], ...]:
        """
        Reconstructs the exact past_key_values tuple required by HuggingFace Transformer.forward()
        from VAKV-managed memory tiers (restoring from CPU/Disk if offloaded).
        """
        layer_kvs = []
        for l_idx in range(num_layers):
            layer_blocks = [b for b in self.blocks.values() if b.session_id == session_id and b.layer_idx == l_idx]
            if not layer_blocks:
                continue

            # Ensure all blocks for this layer are restored to GPU/Primary Memory
            k_chunks = []
            v_chunks = []
            for blk in layer_blocks:
                if blk.tier != MemoryTier.GPU:
                    self._swap_to_tier(blk, MemoryTier.GPU)
                    self.cache_misses += 1
                else:
                    self.cache_hits += 1

                if blk.k_tensor is not None and blk.v_tensor is not None:
                    k_chunks.append(blk.k_tensor)
                    v_chunks.append(blk.v_tensor)

            if k_chunks and v_chunks:
                full_k = torch.cat(k_chunks, dim=-2)
                full_v = torch.cat(v_chunks, dim=-2)
                layer_kvs.append((full_k, full_v))

        self.rebalance_tiers()
        return tuple(layer_kvs)

    def touch_blocks(
        self,
        block_ids: List[str],
        query_tensor: Optional[torch.Tensor] = None,
        updated_attn_scores: Optional[Dict[str, float]] = None
    ):
        now = time.perf_counter()
        for b_id in block_ids:
            if b_id in self.blocks:
                blk = self.blocks[b_id]
                blk.access_count += 1
                blk.last_access_time = now
                if updated_attn_scores and b_id in updated_attn_scores:
                    blk.attention_score = updated_attn_scores[b_id]

                if blk.tier == MemoryTier.GPU:
                    self.cache_hits += 1
                else:
                    self.cache_misses += 1
                    if self.policy not in ["UNPAGED", "BASELINE", "STANDARD"]:
                        self._swap_to_tier(blk, MemoryTier.GPU)

        self.rebalance_tiers()

    def predict_and_prefetch(self, session_id: str, upcoming_tokens_est: int = 512):
        if self.policy not in ["AMVM", "VAKV"]:
            return

        session_blocks = [b for b in self.blocks.values() if b.session_id == session_id and b.tier != MemoryTier.GPU]
        now = time.perf_counter()
        weights = {"attn": 0.50, "recency": 0.40, "freq": 0.05, "prefix": 0.05}
        session_blocks.sort(key=lambda b: b.calculate_utility(now, weights), reverse=True)

        gpu_count = sum(1 for b in self.blocks.values() if b.tier == MemoryTier.GPU)
        available_gpu_slots = self.gpu_blocks_max - gpu_count

        for blk in session_blocks[:max(0, available_gpu_slots)]:
            self._swap_to_tier(blk, MemoryTier.GPU)

    def rebalance_tiers(self):
        now = time.perf_counter()

        if self.policy in ["UNPAGED", "BASELINE", "STANDARD"]:
            gpu_blocks = [b for b in self.blocks.values() if b.tier != MemoryTier.EVICTED]
            if len(gpu_blocks) > self.gpu_blocks_max:
                self.oom_events += 1
                excess = len(gpu_blocks) - self.gpu_blocks_max
                sorted_blocks = sorted(gpu_blocks, key=lambda x: x.last_access_time)
                for b in sorted_blocks[:excess]:
                    b.tier = MemoryTier.EVICTED
            return

        elif self.policy in ["AMVM", "VAKV"]:
            weights = {"attn": 0.45, "recency": 0.35, "freq": 0.10, "prefix": 0.10}
            active_blocks = [b for b in self.blocks.values() if b.tier != MemoryTier.EVICTED]

            util_scores = [(blk, blk.calculate_utility(now, weights)) for blk in active_blocks]
            util_scores.sort(key=lambda x: x[1], reverse=True)

            for idx, (blk, util) in enumerate(util_scores):
                if idx < self.gpu_blocks_max:
                    target_tier = MemoryTier.GPU
                elif idx < self.gpu_blocks_max + self.host_blocks_max:
                    target_tier = MemoryTier.HOST
                elif idx < self.gpu_blocks_max + self.host_blocks_max + self.nvme_blocks_max:
                    target_tier = MemoryTier.NVME
                else:
                    target_tier = MemoryTier.EVICTED

                if blk.tier != target_tier:
                    self._swap_to_tier(blk, target_tier)

    def _swap_to_tier(self, block: RealKVBlock, target_tier: str):
        t0 = time.perf_counter()

        if target_tier == MemoryTier.GPU:
            if block.disk_file_path and os.path.exists(block.disk_file_path):
                tensors = torch.load(block.disk_file_path)
                block.k_tensor = _int4_load(tensors["k"])
                block.v_tensor = _int4_load(tensors["v"])
                try:
                    os.remove(block.disk_file_path)
                except Exception:
                    pass
                block.disk_file_path = None
                block.compressed = False
                block.compression_ratio = 1.0
            elif block.k_tensor is not None:
                device = "cuda" if torch.cuda.is_available() else "cpu"
                block.k_tensor = block.k_tensor.to(device)
                block.v_tensor = block.v_tensor.to(device)

        elif target_tier == MemoryTier.HOST:
            if block.k_tensor is not None:
                block.k_tensor = block.k_tensor.to("cpu")
            if block.v_tensor is not None:
                block.v_tensor = block.v_tensor.to("cpu")

        elif target_tier == MemoryTier.NVME:
            if block.k_tensor is not None and block.v_tensor is not None:
                # group-wise asymmetric INT4 with per-group fp16 scale/min (see app/core/vakv/quant.py)
                fpath = os.path.join(TEMP_NVME_DIR, f"{block.block_id}.pt")
                torch.save({"k": _int4_dump(block.k_tensor), "v": _int4_dump(block.v_tensor)}, fpath)
                block.disk_file_path = fpath
                block.k_tensor = None
                block.v_tensor = None
                block.compressed = True
                block.compression_ratio = 0.25

        elif target_tier == MemoryTier.EVICTED:
            block.k_tensor = None
            block.v_tensor = None
            if block.disk_file_path and os.path.exists(block.disk_file_path):
                try:
                    os.remove(block.disk_file_path)
                except Exception:
                    pass
                block.disk_file_path = None

        block.tier = target_tier
        self.page_swaps += 1

        t1 = time.perf_counter()
        swap_ms = (t1 - t0) * 1000.0
        self.total_swap_latency_ms += swap_ms

    def get_stats(self) -> MemoryStats:
        gpu_blocks = sum(1 for b in self.blocks.values() if b.tier == MemoryTier.GPU)
        host_blocks = sum(1 for b in self.blocks.values() if b.tier == MemoryTier.HOST)
        nvme_blocks = sum(1 for b in self.blocks.values() if b.tier == MemoryTier.NVME)

        gpu_vram_used = sum(b.get_memory_bytes() for b in self.blocks.values() if b.tier == MemoryTier.GPU) / (1024 * 1024)
        host_ram_used = sum(b.get_memory_bytes() for b in self.blocks.values() if b.tier == MemoryTier.HOST) / (1024 * 1024)
        nvme_disk_used = sum(b.get_memory_bytes() for b in self.blocks.values() if b.tier == MemoryTier.NVME) / (1024 * 1024)

        total_requests = self.cache_hits + self.cache_misses
        hit_rate = (self.cache_hits / total_requests * 100.0) if total_requests > 0 else 100.0

        allocated_tokens = sum(b.token_count for b in self.blocks.values() if b.tier != MemoryTier.EVICTED)
        capacity_tokens = len(self.blocks) * self.block_size_tokens
        fragmentation = 1.0 - (allocated_tokens / capacity_tokens) if capacity_tokens > 0 else 0.0

        return MemoryStats(
            policy=self.policy,
            total_blocks_allocated=len(self.blocks),
            gpu_blocks_used=gpu_blocks,
            gpu_blocks_max=self.gpu_blocks_max,
            host_blocks_used=host_blocks,
            host_blocks_max=self.host_blocks_max,
            nvme_blocks_used=nvme_blocks,
            nvme_blocks_max=self.nvme_blocks_max,
            gpu_vram_used_mb=round(gpu_vram_used, 2),
            gpu_vram_max_mb=round(self.gpu_vram_limit_mb, 2),
            host_ram_used_mb=round(host_ram_used, 2),
            nvme_disk_used_mb=round(nvme_disk_used, 2),
            cache_hit_count=self.cache_hits,
            cache_miss_count=self.cache_misses,
            hit_rate=round(hit_rate, 2),
            page_swaps=self.page_swaps,
            swap_latency_ms=round(self.total_swap_latency_ms, 3),
            fragmentation_ratio=round(fragmentation, 4),
            oom_event_count=self.oom_events
        )

    def reset(self):
        for b in self.blocks.values():
            if b.disk_file_path and os.path.exists(b.disk_file_path):
                try:
                    os.remove(b.disk_file_path)
                except Exception:
                    pass
        self.blocks.clear()
        self.cache_hits = 0
        self.cache_misses = 0
        self.page_swaps = 0
        self.total_swap_latency_ms = 0.0
        self.oom_events = 0
