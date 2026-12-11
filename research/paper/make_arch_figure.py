"""Architecture diagram of VAKV (Fig. 1)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 7})

fig, ax = plt.subplots(figsize=(6.4, 3.0), dpi=300)
ax.set_xlim(0, 100)
ax.set_ylim(0, 80)
ax.axis("off")


def box(x, y, w, h, text, fc, ec="#333333", fs=6.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5", fc=fc, ec=ec, lw=0.7))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal")


def arrow(x0, y0, x1, y1, text="", style="-|>", color="#333333", ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=7, color=color, lw=0.7, ls=ls))
    if text:
        ax.text((x0 + x1) / 2 + 1, (y0 + y1) / 2, text, fontsize=5.5, color=color, va="center")


# transformer layer
box(2, 58, 40, 19, "", "#eef3fa")
ax.text(22, 74.5, "Decoder layer $\\ell$ (HF Transformers)", ha="center", fontsize=6.5, weight="bold")
box(4, 60, 16, 10, "q/k/v proj\n+ RoPE", "white")
box(24, 60, 16, 10, "SDPA\nattention", "white")
arrow(20, 65, 24, 65)

# query hook
box(48, 66, 22, 10, "Query hook\n(last-token $q_\\ell$)", "#fff4e0")
arrow(12, 70, 48, 71, "", color="#b5651d")

# cache
box(2, 33, 96, 20, "", "#eef7ef")
ax.text(50, 50.5, "VAKVCache (drop-in transformers.Cache)", ha="center", fontsize=6.5, weight="bold")
box(4, 35, 28, 12, "Block table + metadata\n$k^{max}, k^{min}$, EMA score,\nlast use, use count", "white", fs=5.5)
box(36, 35, 28, 12, "Scorer & selector\nbound $a_i$, utility $U_i$\nsink + recent + top-$k$", "white", fs=5.5)
box(68, 35, 28, 12, "Gather / prefetch\n(side CUDA stream)\nrebalance every $R$ steps", "white", fs=5.5)
arrow(59, 66, 50, 47.5, "", color="#b5651d")
arrow(12, 60, 12, 53.5, "update(k,v)")
arrow(82, 53.5, 32, 60, "K,V for layer", color="#1f6fb4")

# tiers
box(4, 6, 28, 18, "HOT\nGPU VRAM, fp16\nbudget $H$ tok/layer", "#d6e6f7", fs=6)
box(36, 6, 28, 18, "WARM\npinned host DRAM, fp16\nbudget $W$ tok/layer", "#fbe9c6", fs=6)
box(68, 6, 28, 18, "COLD\nNVMe file, INT4 (g=32)\nwrite-once copy", "#e3e3e3", fs=6)
arrow(18, 33, 18, 24.5, style="<|-|>")
arrow(50, 33, 50, 24.5, style="<|-|>", text="H2D")
arrow(82, 33, 82, 24.5, style="<|-|>", text="read+dequant")
arrow(32.5, 12, 35.5, 12, style="<|-|>")
arrow(64.5, 12, 67.5, 12, style="<|-|>")
ax.text(50, 1.5, "demotion is free when a lower-tier copy exists (KV blocks are immutable)", ha="center",
        fontsize=5.5, style="italic")

fig.savefig(os.path.join(OUT, "fig_arch.png"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "fig_arch.pdf"), bbox_inches="tight")
print("ok")
