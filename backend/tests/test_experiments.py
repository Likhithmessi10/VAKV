import pytest
from app.benchmarks.needle_haystack import NeedleInHaystackBenchmark
from app.benchmarks.multi_turn_agent import MultiTurnAgentBenchmark

@pytest.mark.asyncio
async def test_needle_haystack_benchmark():
    results = await NeedleInHaystackBenchmark.run(policy="AMVM", context_sizes=[4096, 16384])
    assert len(results) == 2
    # placement simulation: no model runs, so task accuracy/latency must not be reported
    assert results[0]["accuracy_percent"] is None
    assert results[0]["tpot_ms"] is None
    assert results[0]["status"] == "SUCCESS"
    assert 0.0 <= results[0]["cache_hit_rate"] <= 100.0

@pytest.mark.asyncio
async def test_multi_turn_agent_benchmark():
    results = await MultiTurnAgentBenchmark.run(policy="AMVM", num_turns=5, tokens_per_turn=256)
    assert results["total_turns_requested"] == 5
    assert results["turns_completed"] == 5
    assert len(results["turn_logs"]) == 5
