import time
import random
import asyncio
from typing import Dict, Any, List
from app.core.memory_manager import VirtualMemoryManager

class RULERBenchmarkRunner:
    """Evaluates effective context window length, variable tracking, and aggregation under long sequence lengths."""

    @staticmethod
    async def run(
        policy: str,
        context_sizes: List[int] = [4096, 16384, 32768, 65536, 131072],
        gpu_vram_mb: float = 8192.0
    ) -> List[Dict[str, Any]]:
        results = []
        for ctx_tokens in context_sizes:
            mm = VirtualMemoryManager(policy=policy, gpu_vram_limit_mb=gpu_vram_mb)

            blocks = mm.allocate_blocks_for_session(
                session_id=f"ruler_{ctx_tokens}",
                token_count=ctx_tokens
            )

            # Variable tracking keys distributed randomly
            key_indices = [int(len(blocks) * p) for p in [0.1, 0.35, 0.6, 0.85] if int(len(blocks) * p) < len(blocks)]
            key_block_ids = [blocks[idx].block_id for idx in key_indices]
            
            for b_id in key_block_ids:
                mm.blocks[b_id].attention_score = 0.95

            mm.touch_blocks(key_block_ids)
            stats = mm.get_stats()

            if policy in ["UNPAGED", "BASELINE"] and stats.total_blocks_allocated > stats.gpu_blocks_max:
                # Placement simulation only (no model is executed): accuracy/latency are not measured here.
                accuracy = None
                ttft_ms = None
                tpot_ms = None
                throughput = None
                status = "OOM_FAILURE"
            else:
                # Placement simulation only (no model is executed): accuracy/latency are not measured here.
                accuracy = None
                ttft_ms = None
                tpot_ms = None
                throughput = None
                status = "SUCCESS"

            results.append({
                "benchmark": "RULER",
                "context_tokens": ctx_tokens,
                "policy": policy,
                "status": status,
                "accuracy_percent": accuracy,
                "ttft_ms": ttft_ms,
                "tpot_ms": tpot_ms,
                "throughput_tps": throughput,
                "gpu_vram_used_mb": stats.gpu_vram_used_mb,
                "host_ram_used_mb": stats.host_ram_used_mb,
                "nvme_disk_used_mb": stats.nvme_disk_used_mb,
                "cache_hit_rate": stats.hit_rate,
                "page_swaps": stats.page_swaps
            })
            await asyncio.sleep(0.01)

        return results
