import time
import random
import asyncio
from typing import Dict, Any, List
from app.core.memory_manager import VirtualMemoryManager

class SyntheticLongConversationRunner:
    """Evaluates compounding context in 50-turn synthetic dialogues with systemic prompt prefixes."""

    @staticmethod
    async def run(
        policy: str,
        turns: int = 50,
        gpu_vram_mb: float = 8192.0
    ) -> List[Dict[str, Any]]:
        results = []
        mm = VirtualMemoryManager(policy=policy, gpu_vram_limit_mb=gpu_vram_mb)

        # Allocate System Prompt prefix
        sys_blocks = mm.allocate_blocks_for_session("synth_sys", token_count=1024, is_prefix=True)
        running_token_cnt = 1024

        for t in range(1, turns + 1):
            turn_tokens = random.randint(400, 800)
            running_token_cnt += turn_tokens

            turn_blocks = mm.allocate_blocks_for_session(
                session_id=f"synth_turn_{t}",
                token_count=turn_tokens
            )

            # Touch system prompt + recent turn blocks
            touch_ids = [b.block_id for b in sys_blocks] + [b.block_id for b in turn_blocks]
            mm.touch_blocks(touch_ids)
            mm.predict_and_prefetch(f"synth_turn_{t}")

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
                "benchmark": "Synthetic Long Conversation",
                "turn": t,
                "context_tokens": running_token_cnt,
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
