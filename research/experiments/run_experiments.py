"""Real-hardware evaluation of VAKV. Every number in the paper comes from the JSONL files
written by this script (research/experiments/results/*.jsonl).

Usage:
    python run_experiments.py fidelity
    python run_experiments.py scaling
    python run_experiments.py accuracy
    python run_experiments.py ablation
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import random
import sys
import time
import zlib

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "backend"))

from app.core.vakv import VAKVConfig  # noqa: E402
from app.core.vakv.runner import generate, load_model, make_cache  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS, exist_ok=True)
COLD_DIR = os.path.join(RESULTS, "_cold_tier")

M05 = "Qwen/Qwen2.5-0.5B-Instruct"
M15 = "Qwen/Qwen2.5-1.5B-Instruct"

FILLER = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
WORDS = ["apple", "river", "candle", "violin", "harbor", "falcon", "meadow", "copper", "lantern", "glacier",
         "orchid", "pepper", "saddle", "thunder", "walnut", "zephyr", "basalt", "cobalt", "dune", "ember",
         "fjord", "garnet", "hazel", "iris", "jasper", "kelp", "lilac", "maple", "nectar", "onyx"]


# ----------------------------------------------------------------------------- utils
def env_info():
    info = {"python": platform.python_version(), "torch": torch.__version__, "os": platform.platform()}
    import transformers
    info["transformers"] = transformers.__version__
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(gpu=p.name, gpu_mem_mb=p.total_memory / 2**20, cuda=torch.version.cuda)
    try:
        import psutil
        info["host_ram_gb"] = psutil.virtual_memory().total / 2**30
        info["cpu"] = platform.processor()
    except Exception:
        pass
    return info


def log(name: str, rec: dict):
    rec["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(os.path.join(RESULTS, f"{name}.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    print(name, {k: v for k, v in rec.items() if k not in ("tokens", "logits", "text")}, flush=True)


def cleanup(cache=None):
    if cache is not None and hasattr(cache, "close"):
        cache.close()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def chat_ids(tok, user: str) -> torch.Tensor:
    msgs = [{"role": "user", "content": user}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return tok(text, return_tensors="pt").input_ids


def filler_ids(tok, n_tokens: int) -> str:
    per = len(tok(FILLER).input_ids)
    return FILLER * max(1, n_tokens // per)


def passkey_prompt(tok, ctx: int, depth: float, rng: random.Random):
    key = str(rng.randint(10000, 99999))
    body = filler_ids(tok, ctx - 120)
    cut = int(len(body) * depth)
    cut = body.rfind(". ", 0, cut) + 2 if cut > 0 else 0
    needle = f"The pass key is {key}. Remember it. {key} is the pass key. "
    text = ("There is an important info hidden inside a lot of irrelevant text. Find it and memorize it. "
            "I will quiz you about the important information there.\n\n" + body[:cut] + needle + body[cut:]
            + "\n\nWhat is the pass key? Answer with the number only.")
    return chat_ids(tok, text), key


def multikey_prompt(tok, ctx: int, depth: float, rng: random.Random, n_keys: int = 16):
    words = rng.sample(WORDS, n_keys)
    vals = {w: str(rng.randint(1000000, 9999999)) for w in words}
    target = rng.choice(words)
    body = filler_ids(tok, ctx - 30 * n_keys - 100)
    sents = body.split(". ")
    # spread distractor keys uniformly, place the target at the requested depth
    slots = sorted(rng.sample(range(1, len(sents) - 1), n_keys - 1))
    t_slot = max(1, min(len(sents) - 2, int(len(sents) * depth)))
    inserts = {s: w for s, w in zip(slots, [w for w in words if w != target])}
    inserts[t_slot] = target
    out = []
    for i, s in enumerate(sents):
        if i in inserts:
            w = inserts[i]
            out.append(f"One of the special magic numbers for {w} is: {vals[w]}")
        out.append(s)
    text = ("Some special magic numbers are hidden in the following text. Memorize them.\n\n" + ". ".join(out)
            + f"\n\nWhat is the special magic number for {target}? Answer with the number only.")
    return chat_ids(tok, text), vals[target]


def code_prompt(tok, ctx: int):
    """Long-code workload: real Python source of the installed transformers library."""
    import transformers
    base = os.path.dirname(transformers.__file__)
    files = ["models/llama/modeling_llama.py", "models/qwen2/modeling_qwen2.py", "cache_utils.py",
             "generation/utils.py", "modeling_utils.py"]
    text = ""
    for f in files:
        text += f"\n# ===== {f} =====\n" + open(os.path.join(base, f), encoding="utf-8").read()
    body = tok.decode(tok(text).input_ids[: ctx - 80])
    return chat_ids(tok, body + "\n\nExplain in detail what the code above does.")


def method_cache(method: str, model, ctx: int):
    """Return (cache_kind, VAKVConfig|None) for a named method."""
    B = 64
    base = dict(block_size=B, cold_dir=COLD_DIR)
    if method == "full":
        return "full", None
    if method == "hf_offload":
        return "hf_offload", None
    if method == "vakv_lossless":
        return "vakv", VAKVConfig(mode="lossless", hot_tokens=1024, **base)
    sparse = dict(mode="sparse", hot_tokens=1024, warm_tokens=4096, attn_budget_tokens=2048,
                  sink_blocks=1, recent_blocks=4, rebalance_interval=8, cold_format="int4", **base)
    table = {
        "vakv_sparse": dict(selection="utility"),
        "vakv_sparse_fp16cold": dict(selection="utility", cold_format="fp16"),
        "attn_only": dict(selection="attention"),
        "recency_only": dict(selection="recency"),
        "window": dict(selection="window"),
    }
    if method in table:
        return "vakv", VAKVConfig(**{**sparse, **table[method]})
    raise ValueError(method)


def run_one(model, ids, method, max_new_tokens, keep_logits=False, stop_ids=None):
    kind, cfg = method_cache(method, model, ids.shape[1])
    cache = make_cache(kind, model, cfg)
    try:
        res = generate(model, ids, cache, max_new_tokens=max_new_tokens, prefill_chunk=1024,
                       keep_logits=keep_logits, stop_ids=stop_ids)
        res["status"] = "ok"
    except torch.OutOfMemoryError:
        res = {"status": "oom", "prompt_tokens": ids.shape[1]}
    finally:
        cleanup(cache)
    if cfg is not None:
        res["config"] = cfg.to_dict()
    return res


# ----------------------------------------------------------------------- experiments
def exp_fidelity(args):
    """Token/logit agreement of each method against the full-GPU cache."""
    rng = random.Random(0)
    for mname in [M05, M15]:
        model, tok = load_model(mname)
        for ctx in [2048, 4096, 8192]:
            ids = code_prompt(tok, ctx)
            ref = run_one(model, ids, "full", 64, keep_logits=True)
            if ref["status"] != "ok":
                log("fidelity", {"model": mname, "ctx": ids.shape[1], "method": "full", "status": "oom"})
                continue
            for method in ["vakv_lossless", "vakv_sparse", "window", "attn_only", "recency_only"]:
                r = run_one(model, ids, method, 64, keep_logits=True)
                if r["status"] != "ok":
                    log("fidelity", {"model": mname, "ctx": ids.shape[1], "method": method, "status": "oom"})
                    continue
                # teacher-free comparison: agreement up to the first divergence, plus first-step logit error
                n = min(len(r["tokens"]), len(ref["tokens"]))
                agree = sum(a == b for a, b in zip(r["tokens"][:n], ref["tokens"][:n])) / n
                first_div = next((i for i in range(n) if r["tokens"][i] != ref["tokens"][i]), n)
                k = min(first_div + 1, len(r["logits"]), len(ref["logits"]))
                maxdiff = max(float((a - b).abs().max()) for a, b in zip(r["logits"][:k], ref["logits"][:k]))
                log("fidelity", {"model": mname, "ctx": ids.shape[1], "method": method, "status": "ok",
                                 "token_agreement": agree, "first_divergence": first_div, "n_tokens": n,
                                 "max_abs_logit_diff_until_divergence": maxdiff})
        del model
        cleanup()


def exp_fidelity_tf(args):
    """Teacher-forced fidelity: every method decodes the full-cache continuation; per-step top-1
    agreement and KL(p_full || p_method) of the next-token distributions."""
    import torch.nn.functional as F
    for mname in [M05, M15]:
        model, tok = load_model(mname)
        for ctx in [4096, 8192]:
            ids = code_prompt(tok, ctx)
            ref = run_one(model, ids, "full", 64, keep_logits=True)
            if ref["status"] != "ok":
                ref = run_one(model, ids, "vakv_lossless", 64, keep_logits=True)  # exact (verified) reference
                ref_src = "vakv_lossless"
            else:
                ref_src = "full"
            forced = ref["tokens"]
            for method in ["vakv_lossless", "vakv_sparse", "vakv_sparse_fp16cold", "attn_only", "recency_only", "window"]:
                kind, cfg = method_cache(method, model, ids.shape[1])
                cache = make_cache(kind, model, cfg)
                try:
                    r = generate(model, ids, cache, keep_logits=True, forced_tokens=forced)
                finally:
                    cleanup(cache)
                n = min(len(r["logits"]), len(ref["logits"]))
                top1 = sum(int(r["logits"][i].argmax()) == int(ref["logits"][i].argmax()) for i in range(n)) / n
                kls = [float(F.kl_div(F.log_softmax(r["logits"][i], -1), F.log_softmax(ref["logits"][i], -1),
                                      log_target=True, reduction="sum")) for i in range(n)]
                log("fidelity_tf", {"model": mname, "ctx": ids.shape[1], "method": method, "reference": ref_src,
                                    "steps": n, "top1_agreement": top1, "kl_mean": sum(kls) / n, "kl_max": max(kls)})
        del model
        cleanup()


def exp_scaling(args):
    """Peak GPU memory, TTFT and TPOT vs. context length."""
    model, tok = load_model(M15)
    methods = ["full", "hf_offload", "vakv_lossless", "vakv_sparse"]
    for ctx in [4096, 8192, 16384, 24576, 32000]:
        ids = code_prompt(tok, ctx)
        for method in methods:
            for rep in range(args.reps):
                r = run_one(model, ids, method, 33)
                r.pop("tokens", None)
                log("scaling", {"model": M15, "ctx": ids.shape[1], "method": method, "rep": rep, **r})
                if r["status"] == "oom":
                    break


def exp_accuracy(args):
    """Passkey and multi-key needle retrieval accuracy."""
    model, tok = load_model(M15)
    stop = [tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")]
    # vakv_lossless omitted: bit-identical to full (see fidelity), so its accuracy equals full by construction
    methods = ["full", "vakv_sparse", "attn_only", "recency_only", "window", "vakv_sparse_fp16cold"]
    for task in ["passkey", "multikey"]:
        for ctx in [4096, 8192, 16384]:
            for depth in [0.1, 0.3, 0.5, 0.7, 0.9]:
                for seed in range(min(args.seeds, 1)):  # 1 seed x 5 depths per length (time budget)
                    rng = random.Random(zlib.crc32(f"{task}-{ctx}-{depth}-{seed}".encode()))
                    build = passkey_prompt if task == "passkey" else multikey_prompt
                    ids, answer = build(tok, ctx, depth, rng)
                    for method in methods:
                        r = run_one(model, ids, method, 16, stop_ids=stop)
                        text = tok.decode(r.get("tokens", []), skip_special_tokens=True)
                        log("accuracy", {"task": task, "model": M15, "ctx": ids.shape[1], "depth": depth,
                                         "seed": seed, "method": method, "status": r["status"],
                                         "answer": answer, "text": text, "correct": answer in text,
                                         "hot_hit_ratio": r.get("vakv_stats", {}).get("hot_hit_ratio"),
                                         "tpot_ms": r.get("tpot_ms_median")})


def exp_ablation_hot(args):
    """Lossless mode: hot budget x prefetch at 16K (reduced grid, 1 rep)."""
    model, tok = load_model(M15)
    ids, _ = passkey_prompt(tok, 16384, 0.5, random.Random(7))
    for hot in [0, 1024, 4096]:
        for prefetch in [False, True]:
            cfg = VAKVConfig(mode="lossless", hot_tokens=hot, block_size=64, cold_dir=COLD_DIR, prefetch=prefetch)
            cache = make_cache("vakv", model, cfg)
            r = generate(model, ids, cache, max_new_tokens=33)
            cleanup(cache)
            r.pop("tokens", None)
            log("ablation_hot", {"ctx": ids.shape[1], "hot_tokens": hot, "prefetch": prefetch, "rep": 0, **r})


def exp_ablation(args):
    """Lossless: hot budget vs TPOT/memory. Sparse: attention budget vs accuracy and hit ratio."""
    model, tok = load_model(M15)
    rng = random.Random(7)
    ids, _ = passkey_prompt(tok, 16384, 0.5, rng)
    for hot in [0, 256, 1024, 4096, 8192]:
        cfg = VAKVConfig(mode="lossless", hot_tokens=hot, block_size=64, cold_dir=COLD_DIR)
        for prefetch in [True, False]:
            cfg.prefetch = prefetch
            for rep in range(args.reps):
                cache = make_cache("vakv", model, cfg)
                r = generate(model, ids, cache, max_new_tokens=33)
                cleanup(cache)
                r.pop("tokens", None)
                log("ablation_hot", {"ctx": ids.shape[1], "hot_tokens": hot, "prefetch": prefetch, "rep": rep, **r})
    stop = [tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")]
    for budget in [512, 1024, 2048, 4096]:
        for sel in ["utility", "attention", "window"]:
            for depth in [0.1, 0.3, 0.5, 0.7, 0.9]:
                rng = random.Random(int(depth * 100) + budget)
                ids2, answer = multikey_prompt(tok, 16384, depth, rng)
                cfg = VAKVConfig(mode="sparse", hot_tokens=1024, warm_tokens=4096, attn_budget_tokens=budget,
                                 selection=sel, block_size=64, cold_dir=COLD_DIR)
                cache = make_cache("vakv", model, cfg)
                r = generate(model, ids2, cache, max_new_tokens=16, stop_ids=stop)
                cleanup(cache)
                text = tok.decode(r["tokens"], skip_special_tokens=True)
                log("ablation_budget", {"ctx": ids2.shape[1], "budget": budget, "selection": sel, "depth": depth,
                                        "correct": answer in text, "text": text,
                                        "hot_hit_ratio": r["vakv_stats"]["hot_hit_ratio"],
                                        "tpot_ms": r["tpot_ms_median"], "peak_decode_mb": r["peak_decode_mb"]})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["fidelity", "fidelity_tf", "scaling", "accuracy", "ablation", "ablation_hot", "env"])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seeds", type=int, default=2)
    a = ap.parse_args()
    with open(os.path.join(RESULTS, "environment.json"), "w") as f:
        json.dump(env_info(), f, indent=2)
    if a.exp != "env":
        torch.manual_seed(0)
        {"fidelity": exp_fidelity, "fidelity_tf": exp_fidelity_tf, "scaling": exp_scaling, "accuracy": exp_accuracy, "ablation": exp_ablation, "ablation_hot": exp_ablation_hot}[a.exp](a)
