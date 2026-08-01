import time
import random
import asyncio
from typing import Dict, Any, List
from app.core.memory_manager import VirtualMemoryManager

class MultiTurnAgentBenchmark:
    """Simulates 50-step autonomous LLM agent execution trace with compounding context history."""
    
    @staticmethod
    async def run(
        policy: str,
        num_turns: int = 50,
        tokens_per_turn: int = 1024,
        gpu_vram_mb: float = 8192.0
    ) -> Dict[str, Any]:
        mm = VirtualMemoryManager(
            policy=policy,
            gpu_vram_limit_mb=gpu_vram_mb,
            host_ram_limit_mb=32768.0,
            nvme_limit_mb=131072.0
        )

        turn_logs = []
        cum_tokens = 0
        total_swaps = 0

        session_id = f"agent_session_{policy}"

        # System prompt block
        sys_blocks = mm.allocate_blocks_for_session(session_id=f"{session_id}_sys", token_count=512, is_prefix=True)
        sys_ids = [b.block_id for b in sys_blocks]

        all_active_blocks = list(sys_ids)

        for turn in range(1, num_turns + 1):
            cum_tokens += tokens_per_turn
            
            # Allocate blocks for new turn
            new_blocks = mm.allocate_blocks_for_session(
                session_id=session_id,
                token_count=tokens_per_turn,
                initial_attention_scores=[random.uniform(0.5, 0.95) for _ in range((tokens_per_turn + 15) // 16)]
            )
            all_active_blocks.extend([b.block_id for b in new_blocks])

            # Touch system prompt + recent 3 turns + randomly sampled historical turn (memory retrieval)
            recent_ids = all_active_blocks[-48:]
            random_sample_id = random.choice(all_active_blocks[:max(1, len(all_active_blocks) - 48)])
            
            access_set = list(set(sys_ids + recent_ids + [random_sample_id]))
            
            step_start = time.time()
            mm.touch_blocks(access_set)
            
            if policy == "AMVM":
                mm.predict_and_prefetch(session_id)

            step_latency_ms = (time.time() - step_start) * 1000.0
            stats = mm.get_stats()

            # Check if OOM
            if policy in ["UNPAGED", "PAGED_ATTENTION"] and stats.total_blocks_allocated > stats.gpu_blocks_max:
                turn_logs.append({
                    "turn": turn,
                    "cum_tokens": cum_tokens,
                    "status": "OOM_FAILURE",
                    "gpu_vram_used_mb": stats.gpu_vram_max_mb,
                    "hit_rate": 0.0
                })
                break

            turn_logs.append({
                "turn": turn,
                "cum_tokens": cum_tokens,
                "status": "SUCCESS",
                "gpu_vram_used_mb": stats.gpu_vram_used_mb,
                "host_ram_used_mb": stats.host_ram_used_mb,
                "nvme_disk_used_mb": stats.nvme_disk_used_mb,
                "hit_rate": stats.hit_rate,
                "page_swaps": stats.page_swaps,
                "swap_latency_ms": stats.swap_latency_ms,
                "step_latency_ms": round(step_latency_ms, 2)
            })

            await asyncio.sleep(0.005)

        final_stats = mm.get_stats()
        successful_turns = sum(1 for t in turn_logs if t["status"] == "SUCCESS")

        return {
            "policy": policy,
            "total_turns_requested": num_turns,
            "turns_completed": successful_turns,
            "final_cum_tokens": cum_tokens,
            "completion_rate_percent": round((successful_turns / num_turns) * 100, 1),
            "final_memory_stats": final_stats.model_dump(),
            "turn_logs": turn_logs
        }
