import time
import random
import asyncio
from typing import Dict, Any, List
from app.core.memory_manager import VirtualMemoryManager

class AgentBenchRunner:
    """Evaluates multi-step tool-use trajectories and multi-agent interaction memory footprints."""

    @staticmethod
    async def run(
        policy: str,
        steps: int = 20,
        gpu_vram_mb: float = 8192.0
    ) -> List[Dict[str, Any]]:
        results = []
        mm = VirtualMemoryManager(policy=policy, gpu_vram_limit_mb=gpu_vram_mb)

        # Allocate System & Agent tool schema prefix
        sys_blocks = mm.allocate_blocks_for_session("agent_schema", token_count=2048, is_prefix=True)
        accumulated_tokens = 2048

        for s in range(1, steps + 1):
            # Tool execution output + reasoning tokens
            step_tokens = random.randint(800, 1500)
            accumulated_tokens += step_tokens

            step_blocks = mm.allocate_blocks_for_session(
                session_id=f"agent_step_{s}",
                token_count=step_tokens
            )

            # Touch high utility tool schema and current step
            mm.touch_blocks([b.block_id for b in sys_blocks + step_blocks])
            mm.predict_and_prefetch(f"agent_step_{s}")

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
                "benchmark": "AgentBench",
                "step": s,
                "context_tokens": accumulated_tokens,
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
            await asyncio.sleep(0.005)

        return results
