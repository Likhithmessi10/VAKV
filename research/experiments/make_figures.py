"""Builds every figure and table in the paper from results/*.jsonl. No values are typed in by hand."""
from __future__ import annotations

import json
import os
import statistics
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from run_env import gpu_mem_mb  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(os.path.dirname(HERE), "paper", "figures")
TAB = os.path.join(os.path.dirname(HERE), "paper", "tables")
os.makedirs(OUT, exist_ok=True)
os.makedirs(TAB, exist_ok=True)

LABEL = {"full": "Full-GPU (DynamicCache)", "hf_offload": "HF layer offload", "vakv_lossless": "VAKV-L (lossless)",
         "vakv_sparse": "VAKV-S (utility)", "attn_only": "Attention-only", "recency_only": "Recency-only",
         "window": "Sink+window", "vakv_sparse_fp16cold": "VAKV-S (fp16 cold)"}
STYLE = {"full": ("#444444", "o"), "hf_offload": ("#d98c1f", "s"), "vakv_lossless": ("#1f6fb4", "^"),
         "vakv_sparse": ("#2a9d5c", "D")}

plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.grid": True, "grid.alpha": 0.3,
                     "figure.dpi": 300, "savefig.bbox": "tight"})


def load(name):
    p = os.path.join(RES, f"{name}.jsonl")
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"))
    plt.close(fig)


def write_table(name, header, rows, caption=""):
    with open(os.path.join(TAB, name + ".csv"), "w", encoding="utf-8") as f:
        f.write(",".join(header) + "\n")
        for r in rows:
            f.write(",".join(str(c) for c in r) + "\n")
    with open(os.path.join(TAB, name + ".json"), "w", encoding="utf-8") as f:
        json.dump({"header": header, "rows": rows, "caption": caption}, f, indent=1)


def fmt(x, nd=1):
    return "--" if x is None else f"{x:.{nd}f}"


# ------------------------------------------------------------------ scaling
def scaling():
    rows = load("scaling")
    agg = defaultdict(lambda: defaultdict(list))
    oom = set()
    for r in rows:
        key = (r["method"], r["ctx"])
        if r["status"] == "oom":
            oom.add(key)
            continue
        for m in ("peak_prefill_mb", "peak_decode_mb", "ttft_s", "tpot_ms_median", "base_alloc_mb"):
            agg[key][m].append(r[m])
        if "tiers_mb" in r:
            for t, v in r["tiers_mb"].items():
                agg[key]["tier_" + t].append(v)
    methods = ["full", "hf_offload", "vakv_lossless", "vakv_sparse"]
    ctxs = sorted({r["ctx"] for r in rows})
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.2))
    for m in methods:
        c, mk = STYLE[m]
        xs = [x for x in ctxs if (m, x) in agg]
        peak = [max(med(agg[(m, x)]["peak_prefill_mb"]), med(agg[(m, x)]["peak_decode_mb"])) for x in xs]
        axes[0].plot([x / 1000 for x in xs], peak, color=c, marker=mk, ms=3, lw=1, label=LABEL[m])
        axes[1].plot([x / 1000 for x in xs], [med(agg[(m, x)]["ttft_s"]) for x in xs], color=c, marker=mk, ms=3, lw=1)
        axes[2].plot([x / 1000 for x in xs], [med(agg[(m, x)]["tpot_ms_median"]) for x in xs], color=c, marker=mk, ms=3, lw=1)
        for x in ctxs:
            if (m, x) in oom:
                axes[0].scatter([x / 1000], [gpu_mem_mb()], marker="x", color=c, s=25, zorder=5)
    axes[0].axhline(gpu_mem_mb(), color="red", ls=":", lw=0.8)
    axes[0].text(4, gpu_mem_mb() + 25, "physical VRAM", color="red", fontsize=6)
    axes[0].set_title("Peak GPU memory (MB)")
    axes[1].set_title("TTFT / prefill (s)")
    axes[2].set_title("Decode TPOT (ms)")
    axes[2].set_yscale("log")
    for a in axes:
        a.set_xlabel("Context (K tokens)")
    axes[1].legend(*axes[0].get_legend_handles_labels(), fontsize=6, loc="upper left")
    save(fig, "fig_scaling")

    header = ["Context", "Method", "Peak GPU (MB)", "TTFT (s)", "TPOT (ms)", "Hot KV (MB)", "Warm KV (MB)", "Cold KV (MB)"]
    out = []
    for x in ctxs:
        for m in methods:
            if (m, x) in oom:
                out.append([x, LABEL[m], "OOM", "--", "--", "--", "--", "--"])
                continue
            if (m, x) not in agg:
                continue
            a = agg[(m, x)]
            peak = max(med(a["peak_prefill_mb"]), med(a["peak_decode_mb"]))
            hot = med(a.get("tier_hot", [])) if a.get("tier_hot") else None
            if hot is not None:
                hot += med(a["tier_tail"]) + med(a["tier_meta"])
            out.append([x, LABEL[m], fmt(peak, 0), fmt(med(a["ttft_s"]), 2), fmt(med(a["tpot_ms_median"]), 1),
                        fmt(hot, 0), fmt(med(a["tier_warm"]) if a.get("tier_warm") else None, 0),
                        fmt(med(a["tier_cold"]) if a.get("tier_cold") else None, 0)])
    write_table("table_scaling", header, out, "Memory and latency vs. context length (Qwen2.5-1.5B, median of runs)")


# ------------------------------------------------------------------ fidelity
def fidelity():
    rows = [r for r in load("fidelity") if r["status"] == "ok"]
    methods = ["vakv_lossless", "vakv_sparse", "attn_only", "recency_only", "window"]
    header = ["Model", "Context", "Method", "Token agreement (%)", "First divergence (token)", "Max |dlogit| before divergence"]
    out = []
    for r in sorted(rows, key=lambda r: (r["model"], r["ctx"], methods.index(r["method"]))):
        out.append([r["model"].split("/")[-1], r["ctx"], LABEL[r["method"]], fmt(100 * r["token_agreement"], 1),
                    r["first_divergence"], f"{r['max_abs_logit_diff_until_divergence']:.3g}"])
    write_table("table_fidelity", header, out, "Agreement with the full-GPU cache over 64 greedy tokens")


def fidelity_tf():
    rows = load("fidelity_tf")
    methods = ["vakv_lossless", "vakv_sparse", "vakv_sparse_fp16cold", "attn_only", "recency_only", "window"]
    header = ["Model", "Context", "Method", "Top-1 agreement (%)", "Mean KL (nats)"]
    out = []
    for r in sorted(rows, key=lambda r: (r["model"], r["ctx"], methods.index(r["method"]))):
        out.append([r["model"].split("/")[-1].replace("-Instruct", ""), r["ctx"], LABEL[r["method"]],
                    fmt(100 * r["top1_agreement"], 1), f"{r['kl_mean']:.3f}"])
    write_table("table_fidelity_tf", header, out, "Teacher-forced agreement with the full cache (64 steps)")


# ------------------------------------------------------------------ accuracy
def nominal(ctx):
    return 4096 if ctx < 6000 else (8192 if ctx < 12000 else 16384)


def accuracy():
    rows = load("accuracy")
    for r in rows:
        r["ctx"] = nominal(r["ctx"])
    methods = ["full", "vakv_sparse", "vakv_sparse_fp16cold", "attn_only", "recency_only", "window"]
    acc = defaultdict(list)
    hit = defaultdict(list)
    oomc = defaultdict(int)
    for r in rows:
        k = (r["task"], r["ctx"], r["method"])
        if r["status"] != "ok":
            oomc[k] += 1
            continue
        acc[k].append(1.0 if r["correct"] else 0.0)
        if r.get("hot_hit_ratio") is not None:
            hit[(r["task"], r["method"])].append(r["hot_hit_ratio"])
    tasks = ["passkey", "multikey"]
    ctxs = sorted({r["ctx"] for r in rows})
    header = ["Task", "Context", "n"] + [LABEL[m] for m in methods]
    out = []
    for t in tasks:
        for c in sorted({r["ctx"] for r in rows if r["task"] == t}):
            row = [t, f"{c // 1024}K", len(acc.get((t, c, "full"), []))]
            for m in methods:
                v = acc.get((t, c, m))
                row.append("OOM" if (not v and oomc.get((t, c, m))) else (fmt(100 * statistics.mean(v), 0) if v else "--"))
            out.append(row)
    write_table("table_accuracy", header, out, "Retrieval accuracy (%)")
    hits = [[t, LABEL[m], fmt(100 * statistics.mean(hit[(t, m)]), 1)] for t in tasks for m in methods if hit.get((t, m))]
    write_table("table_hit_ratio", ["Task", "Method", "Hot-tier hit ratio (%)"], hits)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4), sharey=True)
    show = ["full", "vakv_sparse", "attn_only", "recency_only", "window"]
    w = 0.16
    for ai, t in enumerate(tasks):
        cs = sorted({r["ctx"] for r in rows if r["task"] == t})
        for j, m in enumerate(show):
            ys = []
            for c in cs:
                v = acc.get((t, c, m))
                ys.append(100 * statistics.mean(v) if v else 0)
            axes[ai].bar([i + (j - 2) * w for i in range(len(cs))], ys, w, label=LABEL[m])
        axes[ai].set_xticks(range(len(cs)))
        axes[ai].set_xticklabels([f"{c/1000:.0f}K" for c in cs])
        axes[ai].set_title({"passkey": "Passkey retrieval", "multikey": "Multi-key needle (16 keys)"}[t])
        axes[ai].set_xlabel("Context")
    axes[0].set_ylabel("Accuracy (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=6, ncol=5, loc="upper center", frameon=False)
    fig.subplots_adjust(top=0.78)
    save(fig, "fig_accuracy")


# ------------------------------------------------------------------ ablations
def ablation():
    rows = load("ablation_hot")
    if rows:
        agg = defaultdict(lambda: defaultdict(list))
        for r in rows:
            k = (r["hot_tokens"], r["prefetch"])
            agg[k]["tpot"].append(r["tpot_ms_median"])
            agg[k]["peak"].append(max(r["peak_prefill_mb"], r["peak_decode_mb"]))
            agg[k]["h2d"].append(r["vakv_stats"]["h2d_bytes"])
            agg[k]["res"].append(r.get("peak_reserved_decode_mb", float("nan")))
        hots = sorted({k[0] for k in agg})
        fig, ax = plt.subplots(figsize=(3.4, 2.1))
        for pf, c in [(True, "#1f6fb4"), (False, "#999999")]:
            ax.plot(hots, [med(agg[(h, pf)]["tpot"]) for h in hots], marker="o", ms=3, color=c,
                    label="with prefetch" if pf else "no prefetch")
        ax2 = ax.twinx()
        ax2.plot(hots, [med(agg[(h, True)]["peak"]) for h in hots], ls="--", color="#2a9d5c", lw=1, label="peak GPU MB")
        ax2.set_ylabel("Peak GPU (MB)", color="#2a9d5c")
        ax2.grid(False)
        ax.set_xlabel("Hot-tier budget (tokens / layer)")
        ax.set_ylabel("TPOT (ms)")
        ax.legend(fontsize=6, loc="upper right")
        save(fig, "fig_hot_budget")
        out = [[h, "yes" if pf else "no", fmt(med(agg[(h, pf)]["tpot"]), 1), fmt(med(agg[(h, pf)]["peak"]), 0),
                fmt(med(agg[(h, pf)]["res"]), 0)]
               for h in hots for pf in (False, True) if (h, pf) in agg]
        write_table("table_hot_budget", ["Hot tokens/layer", "Prefetch", "TPOT (ms)", "Peak alloc. (MB)",
                                         "Peak reserved (MB)"], out)

    rows = load("ablation_budget")
    if rows:
        agg = defaultdict(list)
        hit = defaultdict(list)
        for r in rows:
            agg[(r["budget"], r["selection"])].append(1.0 if r["correct"] else 0.0)
            hit[(r["budget"], r["selection"])].append(r["hot_hit_ratio"])
        budgets = sorted({k[0] for k in agg})
        fig, ax = plt.subplots(figsize=(3.4, 2.1))
        for sel, c, ls, ms in [("utility", "#2a9d5c", "-", 6), ("attention", "#7b4fb0", "--", 3), ("window", "#d98c1f", "-", 3)]:
            ax.plot(budgets, [100 * statistics.mean(agg[(b, sel)]) for b in budgets], marker="o", ms=ms, color=c, ls=ls,
                    label={"utility": "VAKV-S (utility)", "attention": "Attention-only", "window": "Sink+window"}[sel])
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Attention budget (tokens)")
        ax.set_ylabel("Multi-key accuracy (%)")
        ax.legend(fontsize=6)
        save(fig, "fig_budget")
        out = [[b, s, fmt(100 * statistics.mean(agg[(b, s)]), 0), fmt(100 * statistics.mean(hit[(b, s)]), 1)]
               for b in budgets for s in ("utility", "attention", "window")]
        write_table("table_budget", ["Budget", "Selection", "Accuracy (%)", "Hot hit ratio (%)"], out)


if __name__ == "__main__":
    for f in (scaling, fidelity, fidelity_tf, accuracy, ablation):
        try:
            f()
            print("ok", f.__name__)
        except Exception as e:  # keep going so partial results still render
            print("skip", f.__name__, repr(e))
