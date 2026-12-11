"""Measurement harness: chunked prefill + greedy decode with any cache implementation."""
from __future__ import annotations

import statistics
import time
from typing import Dict, List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from .cache import VAKVCache, VAKVConfig


def load_model(name: str, device: str = "cuda"):
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(
        name,
        dtype=torch.float16 if device == "cuda" else torch.float32,
        attn_implementation="sdpa",
    ).to(device)
    model.eval()
    return model, tok


def make_cache(kind: str, model, vakv_cfg: Optional[VAKVConfig] = None):
    if kind == "full":
        return DynamicCache(config=model.config)
    if kind == "hf_offload":
        return DynamicCache(config=model.config, offloading=True)
    if kind == "vakv":
        return VAKVCache(model, vakv_cfg or VAKVConfig())
    raise ValueError(kind)


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


@torch.no_grad()
def generate(
    model,
    input_ids: torch.Tensor,
    cache,
    max_new_tokens: int = 32,
    prefill_chunk: int = 1024,
    stop_ids: Optional[List[int]] = None,
    keep_logits: bool = False,
    forced_tokens: Optional[List[int]] = None,
) -> Dict:
    device = model.device
    input_ids = input_ids.to(device)
    stop_ids = set(stop_ids or [])
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    base_alloc = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0

    _sync()
    t0 = time.perf_counter()
    n = input_ids.shape[1]
    out = None
    for s in range(0, n, prefill_chunk):
        out = model(input_ids=input_ids[:, s: s + prefill_chunk], past_key_values=cache, use_cache=True, logits_to_keep=1)
    _sync()
    ttft = time.perf_counter() - t0
    peak_prefill = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
    if torch.cuda.is_available():
        # Return cached-but-free prefill activation blocks to the driver before decoding. Applied to every
        # method: on a 4 GB WDDM GPU, reserved-but-unused memory otherwise triggers system-memory fallback.
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    logits = [out.logits[0, -1].float().cpu()] if keep_logits else []
    nxt = out.logits[:, -1:].argmax(-1)
    tokens = [int(nxt)]
    if forced_tokens is not None:  # teacher forcing: feed the reference continuation
        max_new_tokens = len(forced_tokens)
        nxt = torch.tensor([[forced_tokens[0]]], device=device)
    step_times = []
    for _ in range(max_new_tokens - 1):
        if forced_tokens is None and tokens[-1] in stop_ids:
            break
        _sync()
        ts = time.perf_counter()
        out = model(input_ids=nxt, past_key_values=cache, use_cache=True)
        nxt = out.logits[:, -1:].argmax(-1)
        _sync()
        step_times.append(time.perf_counter() - ts)
        tokens.append(int(nxt))
        if forced_tokens is not None:
            nxt = torch.tensor([[forced_tokens[len(tokens) - 1]]], device=device)
        if keep_logits:
            logits.append(out.logits[0, -1].float().cpu())
    peak_decode = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
    peak_reserved = torch.cuda.max_memory_reserved() if torch.cuda.is_available() else 0
    end_alloc = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0

    res = {
        "prompt_tokens": n,
        "tokens": tokens,
        "ttft_s": ttft,
        "tpot_ms_mean": 1000 * statistics.mean(step_times) if step_times else float("nan"),
        "tpot_ms_median": 1000 * statistics.median(step_times) if step_times else float("nan"),
        "peak_prefill_mb": peak_prefill / 2**20,
        "peak_decode_mb": peak_decode / 2**20,
        "base_alloc_mb": base_alloc / 2**20,
        "end_alloc_mb": end_alloc / 2**20,
        "peak_reserved_decode_mb": peak_reserved / 2**20,
    }
    if isinstance(cache, VAKVCache):
        res["tiers_mb"] = {k: v / 2**20 for k, v in cache.tier_bytes().items()}
        res["vakv_stats"] = cache.stats.to_dict()
    if keep_logits:
        res["logits"] = logits
    return res
