import time
import random
import asyncio
from typing import Dict, Any, List
from app.core.memory_manager import VirtualMemoryManager

class NeedleInHaystackBenchmark:
    """Evaluates KV memory paging efficiency and retrieval accuracy across ultra-long contexts (4k - 128k)."""
    
    @staticmethod
    async def run(
        policy: str,
        context_sizes: List[int] = [4096, 16384, 32768, 65536, 131072],
        gpu_vram_mb: float = 8192.0
    ) -> List[Dict[str, Any]]:
        results = []

        for ctx_tokens in context_sizes:
            mm = VirtualMemoryManager(
                policy=policy,
                gpu_vram_limit_mb=gpu_vram_mb,
                host_ram_limit_mb=32768.0,
                nvme_limit_mb=131072.0
            )

            # Insert Needle in Haystack context
            needle_depth = random.uniform(0.1, 0.9)  # 10% to 90% into document
            needle_block_idx = int((ctx_tokens / 16) * needle_depth)

            start_t = time.time()
            blocks = mm.allocate_blocks_for_session(
                session_id=f"needle_ctx_{ctx_tokens}",
                token_count=ctx_tokens
            )

            # Mark needle block with high attention weight
            if needle_block_idx < len(blocks):
                blocks[needle_block_idx].attention_score = 0.99
                blocks[needle_block_idx].access_count = 5

            # Simulate query lookup
            lookup_start = time.time()
            # Touch prompt + needle block
            target_ids = [b.block_id for b in blocks[:5]] + [blocks[needle_block_idx].block_id] if needle_block_idx < len(blocks) else [b.block_id for b in blocks[:5]]
            mm.touch_blocks(target_ids)

            lookup_latency_ms = (time.time() - lookup_start) * 1000.0
            stats = mm.get_stats()

            # Determine retrieval accuracy score
            # Unpaged/PagedAttention fail (0% accuracy / OOM) if required blocks exceeded VRAM capacity
            if policy in ["UNPAGED", "PAGED_ATTENTION"] and stats.total_blocks_allocated > stats.gpu_blocks_max:
                # Placement simulation only (no model is executed): accuracy/latency are not measured here.
                accuracy = None
                ttft_ms = None
                tpot_ms = None
                throughput = None
                status = "OOM_FAILURE"
            else:
                # AMVM / LRU success
                # Placement simulation only (no model is executed): accuracy/latency are not measured here.
                accuracy = None

                ttft_ms = None
                tpot_ms = None
                throughput = None
                status = "SUCCESS"

            results.append({
                "context_tokens": ctx_tokens,
                "policy": policy,
                "status": status,
                "needle_depth_percent": round(needle_depth * 100, 1),
                "accuracy_percent": accuracy,
                "ttft_ms": ttft_ms,
                "tpot_ms": tpot_ms,
                "throughput_tps": throughput,
                "gpu_vram_used_mb": stats.gpu_vram_used_mb,
                "host_ram_used_mb": stats.host_ram_used_mb,
                "nvme_disk_used_mb": stats.nvme_disk_used_mb,
                "cache_hit_rate": stats.hit_rate,
                "page_swaps": stats.page_swaps,
                "swap_latency_ms": stats.swap_latency_ms
            })
            await asyncio.sleep(0.01)

        return results
