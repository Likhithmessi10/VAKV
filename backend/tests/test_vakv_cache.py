import torch
import pytest
from transformers import Qwen2Config, Qwen2ForCausalLM, DynamicCache

from app.core.vakv import VAKVCache, VAKVConfig, quantize_int4, dequantize_int4
from app.core.vakv.runner import generate


def tiny_model():
    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
    )
    cfg._attn_implementation = "sdpa"
    m = Qwen2ForCausalLM(cfg).eval()
    return m


def test_int4_roundtrip_error_bounded():
    x = torch.randn(64, 2, 64)
    q = quantize_int4(x, group_size=32)
    y = dequantize_int4(q)
    g = x.reshape(64, 2, 2, 32)
    step = ((g.amax(-1) - g.amin(-1)) / 15.0).unsqueeze(-1)
    assert ((y - x).abs().reshape(64, 2, 2, 32) <= step * 0.52 + 1e-3).all()  # half a step + fp16 scale rounding
    assert q.nbytes() < x.numel() * 2 * 0.35  # ~4.5 bits/value vs 16


@pytest.mark.parametrize("hot_tokens", [0, 64, 256])
def test_lossless_matches_dynamic_cache(hot_tokens):
    m = tiny_model()
    ids = torch.randint(0, 256, (1, 700))
    ref = generate(m, ids, DynamicCache(config=m.config), max_new_tokens=20, prefill_chunk=128, keep_logits=True)
    cache = VAKVCache(m, VAKVConfig(mode="lossless", block_size=32, hot_tokens=hot_tokens, rebalance_interval=4))
    out = generate(m, ids, cache, max_new_tokens=20, prefill_chunk=128, keep_logits=True)
    assert out["tokens"] == ref["tokens"]
    for a, b in zip(out["logits"], ref["logits"]):
        assert torch.allclose(a, b, atol=1e-4)
    tb = cache.tier_bytes()
    assert tb["hot"] <= hot_tokens * 3 * 2 * 2 * 16 * 4 + 1  # per-layer budget respected
    cache.close()


def test_sparse_mode_runs_and_uses_all_tiers():
    m = tiny_model()
    ids = torch.randint(0, 256, (1, 1200))
    cfg = VAKVConfig(mode="sparse", block_size=32, hot_tokens=128, warm_tokens=256,
                     attn_budget_tokens=256, rebalance_interval=2, cold_format="int4")
    cache = VAKVCache(m, cfg)
    out = generate(m, ids, cache, max_new_tokens=12, prefill_chunk=256)
    assert len(out["tokens"]) == 12
    tb = cache.tier_bytes()
    assert tb["cold"] > 0 and tb["warm"] > 0 and tb["hot"] > 0
    assert cache.get_seq_length() == 1200 + 11
    cache.close()


def test_sparse_with_large_budget_equals_full():
    m = tiny_model()
    ids = torch.randint(0, 256, (1, 300))
    ref = generate(m, ids, DynamicCache(config=m.config), max_new_tokens=10, keep_logits=True)
    cache = VAKVCache(m, VAKVConfig(mode="sparse", block_size=32, attn_budget_tokens=4096))
    out = generate(m, ids, cache, max_new_tokens=10, keep_logits=True)
    assert out["tokens"] == ref["tokens"]
    cache.close()
