import pytest
from app.core.memory_manager import VirtualMemoryManager, MemoryTier

def test_amvm_memory_allocation_and_tiering():
    mm = VirtualMemoryManager(policy="AMVM", gpu_vram_limit_mb=100.0, host_ram_limit_mb=400.0)
    
    # Allocate 1000 tokens (approx 63 blocks of 16 tokens)
    blocks = mm.allocate_blocks_for_session("test_session", token_count=1000)
    assert len(blocks) == 63

    stats = mm.get_stats()
    assert stats.total_blocks_allocated == 63
    assert stats.policy == "AMVM"
    assert stats.gpu_blocks_used > 0

def test_unpaged_oom_behavior():
    # Set small VRAM capacity (e.g., 2 blocks)
    mm = VirtualMemoryManager(policy="UNPAGED", gpu_vram_limit_mb=2.0 * (16 * 1024 / (1024 * 1024)))
    blocks = mm.allocate_blocks_for_session("oom_session", token_count=200)
    
    stats = mm.get_stats()
    # Excess blocks should be evicted in UNPAGED mode
    evicted_count = sum(1 for b in mm.blocks.values() if b.tier == MemoryTier.EVICTED)
    assert evicted_count > 0

def test_prefetching_in_amvm():
    mm = VirtualMemoryManager(policy="AMVM", gpu_vram_limit_mb=10.0, host_ram_limit_mb=100.0)
    blocks = mm.allocate_blocks_for_session("prefetch_session", token_count=500)
    
    # Touch a few blocks
    mm.touch_blocks([blocks[0].block_id, blocks[1].block_id])
    
    # Execute prefetch
    mm.predict_and_prefetch("prefetch_session")
    stats = mm.get_stats()
    assert stats.cache_hit_count >= 2
