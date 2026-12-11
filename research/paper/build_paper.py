"""Builds the VAKV paper (DOCX + PDF via Word, and LaTeX source) from measured results.

All numbers in the Results section are read from research/paper/tables/*.json, which are produced by
research/experiments/make_figures.py from the raw JSONL logs. Edit AUTHORS below with the team's names.
"""
from __future__ import annotations

import json
import os
import subprocess

from docx_ieee import IEEEDoc

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
TAB = os.path.join(HERE, "tables")
ENV = json.load(open(os.path.join(HERE, "..", "experiments", "results", "environment.json")))

# ----------------------------------------------------------------------------- authors
INST = "Dr. RVR NRI INSTITUTE OF TECHNOLOGY - DEEMED TO BE UNIVERSITY"
AUTHORS = [
    {"name": "Punyamanthula Bhagya Madhuri", "role": "Asst. Professor, Dept. CSE (AI&ML)", "inst": INST,
     "place": "Agiripalli, A.P, India", "email": "bhagyamadhuripunyamanthula@gmail.com"},
    {"name": "Mukkamala Likhith Anjaneya Gupta", "role": "Student, Dept. CSE (AI&ML)", "inst": INST,
     "place": "Agiripalli, A.P, India", "email": "mlikhith6@gmail.com"},
    {"name": "Puppala Pavani", "role": "Student, Dept. CSE (AI&ML)", "inst": INST,
     "place": "Agiripalli, A.P, India", "email": "pavanipuppala23@gmail.com"},
    {"name": "Rajala Venkata Lakshmi Mounika", "role": "Student, Dept. CSE (AI&ML)",
     "inst": "NRI Institute of Technology " + INST,
     "place": "Agiripalli, A.P, India", "email": "rajalavenkatalakshmimounika@gmail.com"},
    {"name": "Sirigiri Vijay Prasad", "role": "Student, Dept. CSE (AI&ML)", "inst": INST,
     "place": "Agiripalli, A.P, India", "email": "sirigirivijayprasad123@gmail.com"},
]

TITLE = ("VAKV: Utility-Aware Three-Tier KV-Cache Virtualization for Long-Context LLM Inference "
         "on Memory-Constrained GPUs")
KEYWORDS = ("Large language models, KV cache, memory hierarchy, offloading, sparse attention, "
            "quantization, LLM inference")


def T(name):
    return json.load(open(os.path.join(TAB, name + ".json"), encoding="utf-8"))


# ----------------------------------------------------------------------------- equations (MathML)
EQ_KV = ("<msub><mi>M</mi><mtext>KV</mtext></msub><mo>=</mo><mn>2</mn><mo>&#x22C5;</mo><mi>L</mi>"
         "<mo>&#x22C5;</mo><msub><mi>h</mi><mtext>kv</mtext></msub><mo>&#x22C5;</mo><mi>d</mi><mo>&#x22C5;</mo>"
         "<mi>n</mi><mo>&#x22C5;</mo><mi>s</mi>")
EQ_BOUND = ("<msub><mi>a</mi><mi>i</mi></msub><mo>=</mo><munder><mo>max</mo><mi>h</mi></munder>"
            "<munderover><mo>&#x2211;</mo><mrow><mi>j</mi><mo>=</mo><mn>1</mn></mrow><mi>d</mi></munderover>"
            "<mo>max</mo><mo>(</mo><msub><mi>q</mi><mrow><mi>h</mi><mi>j</mi></mrow></msub>"
            "<msubsup><mi>k</mi><mrow><mi>i</mi><mi>j</mi></mrow><mtext>max</mtext></msubsup><mo>,</mo>"
            "<msub><mi>q</mi><mrow><mi>h</mi><mi>j</mi></mrow></msub>"
            "<msubsup><mi>k</mi><mrow><mi>i</mi><mi>j</mi></mrow><mtext>min</mtext></msubsup><mo>)</mo>")
EQ_UTIL = ("<msub><mi>U</mi><mi>i</mi></msub><mo>=</mo><msub><mi>w</mi><mi>a</mi></msub>"
           "<msub><mover><mi>a</mi><mo>&#x5E;</mo></mover><mi>i</mi></msub><mo>+</mo>"
           "<mfrac><msub><mi>w</mi><mi>r</mi></msub><mrow><mn>1</mn><mo>+</mo><mi>&#x394;</mi>"
           "<msub><mi>t</mi><mi>i</mi></msub><mo>/</mo><mi>R</mi></mrow></mfrac><mo>+</mo>"
           "<msub><mi>w</mi><mi>f</mi></msub><mfrac><mrow><mi>log</mi><mo>(</mo><mn>1</mn><mo>+</mo>"
           "<msub><mi>f</mi><mi>i</mi></msub><mo>)</mo></mrow><mrow><mi>log</mi><mo>(</mo><mn>1</mn><mo>+</mo>"
           "<msub><mi>f</mi><mtext>max</mtext></msub><mo>)</mo></mrow></mfrac><mo>+</mo>"
           "<msub><mi>w</mi><mi>p</mi></msub><mn>&#x1D7D9;</mn><mo>[</mo><mi>i</mi><mo>&#x2208;</mo>"
           "<mi>&#x1D4AE;</mi><mo>]</mo>")
EQ_Q = ("<msub><mover><mi>x</mi><mo>&#x5E;</mo></mover><mi>j</mi></msub><mo>=</mo><msub><mi>m</mi><mi>g</mi></msub>"
        "<mo>+</mo><msub><mi>&#x3B4;</mi><mi>g</mi></msub><mo>&#x22C5;</mo><mtext>round</mtext><mo>(</mo>"
        "<mfrac><mrow><msub><mi>x</mi><mi>j</mi></msub><mo>&#x2212;</mo><msub><mi>m</mi><mi>g</mi></msub></mrow>"
        "<msub><mi>&#x3B4;</mi><mi>g</mi></msub></mfrac><mo>)</mo><mo>,</mo><mspace width='0.5em'/>"
        "<msub><mi>&#x3B4;</mi><mi>g</mi></msub><mo>=</mo><mfrac><mrow><msub><mi>M</mi><mi>g</mi></msub>"
        "<mo>&#x2212;</mo><msub><mi>m</mi><mi>g</mi></msub></mrow><mn>15</mn></mfrac>")
EQ_SEL = ("<msub><mi>&#x1D49C;</mi><mi>t</mi></msub><mo>=</mo><mi>&#x1D4AE;</mi><mo>&#x222A;</mo>"
          "<msub><mi>&#x211B;</mi><mi>t</mi></msub><mo>&#x222A;</mo><munder><mtext>top-</mtext>"
          "<mrow><mi>k</mi></mrow></munder><mo>(</mo><mo>{</mo><msub><mi>U</mi><mi>i</mi></msub><mo>}</mo><mo>)</mo>"
          "<mo>,</mo><mspace width='0.5em'/><mrow><mo>|</mo><msub><mi>&#x1D49C;</mi><mi>t</mi></msub><mo>|</mo></mrow>"
          "<mi>B</mi><mo>=</mo><mi>&#x3B2;</mi>")


TEX = {
    "EQ_KV": r"M_{\mathrm{KV}} = 2 \cdot L \cdot h_{\mathrm{kv}} \cdot d \cdot n \cdot s",
    "EQ_BOUND": r"a_i = \max_h \sum_{j=1}^{d} \max\left(q_{hj} k^{\max}_{ij},\; q_{hj} k^{\min}_{ij}\right)",
    "EQ_UTIL": r"U_i = w_a \hat{a}_i + \frac{w_r}{1+\Delta t_i/R} + w_f \frac{\log(1+f_i)}{\log(1+f_{\max})} + w_p \mathbb{1}[i\in\mathcal{S}]",
    "EQ_Q": r"\hat{x}_j = m_g + \delta_g\,\mathrm{round}\!\left(\frac{x_j-m_g}{\delta_g}\right),\quad \delta_g=\frac{M_g-m_g}{15}",
    "EQ_SEL": r"\mathcal{A}_t = \mathcal{S}\cup\mathcal{R}_t\cup\operatorname{top-}k(\{U_i\}),\quad |\mathcal{A}_t|\,B=\beta",
}


def eq(d, name):
    from latex_ieee import LatexDoc
    d.equation(TEX[name] if isinstance(d, LatexDoc) else globals()[name])


# ----------------------------------------------------------------------------- static sections
def intro(d, R):
    d.section("Introduction")
    d.para("Long-context use of large language models (LLMs) - repository-scale code assistance, multi-document "
           "question answering and multi-turn agents - is dominated at inference time by the key-value (KV) cache. "
           "During autoregressive decoding every layer stores the keys and values of all previous tokens, so the "
           "cache grows linearly with context length:")
    eq(d, "EQ_KV")
    d.para("where *L* is the number of layers, *h*kv the number of KV heads, *d* the head dimension, *n* the number "
           "of tokens and *s* the bytes per element [1], [2]. For Qwen2.5-1.5B (*L* = 28, *h*kv = 2, *d* = 128, fp16) this "
           "is 28 KiB per token, i.e. about 0.9 GiB at 32K tokens - on top of 2.9 GiB of weights. On the 4 GB GPUs "
           "found in student laptops and edge devices the cache, not the model, decides the usable context length.", indent=False)
    d.para("Server-side systems manage the cache inside large GPUs [3], [4], offload whole layers or requests to host "
           "memory and storage [5]-[10], or permanently evict tokens judged unimportant [15]-[19]. Eviction is cheap but "
           "irreversible: a token discarded early cannot be attended to when a later question needs it. Offloading is "
           "lossless but moves the whole cache across PCIe every step. This paper studies the space between the two on "
           "a single consumer GPU and makes four contributions:")
    d.bullets([
        "**VAKV**, a drop-in `transformers` cache that splits each layer's KV state into 64-token blocks placed in a "
        "GPU (hot), pinned host DRAM (warm) or INT4-on-NVMe (cold) tier, with write-once backing copies so that "
        "demotion is free and no information is ever discarded.",
        "Two decode modes over the same store: a *lossless* mode that gathers blocks just in time per layer and is "
        "bit-exact with the full-GPU cache, and a *sparse* mode that attends to a fixed token budget chosen by a "
        "utility score combining a query-aware attention bound [20] with recency, frequency and attention-sink terms.",
        "A measurement harness and an evaluation on an RTX 3050 Laptop GPU (4 GB) with Qwen2.5-0.5B/1.5B [31] up to "
        "32K tokens, covering output fidelity, peak memory, latency and retrieval accuracy against the full-GPU cache, "
        "Hugging Face layer offloading, and sink+window (StreamingLLM-style [17]) baselines.",
        "Ablations of the hot-tier budget, transfer prefetching, the attention budget and the scoring terms, "
        "including results where VAKV is slower or less accurate than a baseline.",
    ])
    d.para(R["intro_summary"])


def related(d):
    d.section("Related Work")
    d.subsection("KV memory management and offloading")
    d.para("vLLM's PagedAttention [3] stores the cache in fixed-size blocks to remove fragmentation, and SGLang [4] "
           "shares prefixes through a radix tree; both keep the active cache in GPU memory. FlexGen [5], "
           "DeepSpeed-Inference [6] and ZeRO-Infinity [7] place weights and activations across GPU, CPU and disk for "
           "throughput-oriented settings. InfiniGen [8] keeps the KV pool in CPU memory and speculatively prefetches "
           "the entries the next layer will attend to. CachedAttention [9], Mooncake [10], CacheGen [11], AdaptCache "
           "[12] and Strata [13] persist or stream KV state across DRAM and SSD to reuse it between requests, and "
           "ShadowKV [14] offloads values while keeping a low-rank key cache on the GPU. VAKV shares the block "
           "abstraction and the DRAM/storage hierarchy but targets a single request on a single small GPU, and "
           "exposes both an exact and a sparse decode path over one store.")
    d.subsection("Eviction and query-aware sparsity")
    d.para("H2O [15] and Scissorhands [16] retain heavy-hitter tokens, StreamingLLM [17] keeps attention-sink tokens "
           "plus a recent window, FastGen [18] adapts the policy per head and SnapKV [19] selects tokens from an "
           "observation window. These methods delete the rest of the cache. Quest [20] instead keeps all pages and "
           "selects the top-*k* by an upper bound of the query-key product computed from per-page channel-wise "
           "minima and maxima; InfLLM [21] retrieves memory units on demand. VAKV uses the Quest bound as the "
           "attention term of its utility score, but backs the unselected blocks with host and storage tiers "
           "instead of assuming GPU residency.")
    d.subsection("KV quantization")
    d.para("KIVI [22] and KVQuant [23] quantize the active cache to 2-4 bits with per-channel or per-token "
           "groups; SmoothQuant [24] addresses activation outliers. VAKV applies quantization only to the cold "
           "tier, so blocks served from the hot and warm tiers are exact, and Section VI isolates the accuracy "
           "effect of INT4 cold storage.")


def design(d):
    d.section("Design")
    d.figure(os.path.join(FIG, "fig_arch.png"), "VAKV architecture. A forward pre-hook captures each layer's "
             "last-token query; the cache scores blocks, gathers the required ones from three tiers and returns "
             "them to attention.", wide=True)
    d.subsection("Block model and tiers")
    d.para("For every layer VAKV keeps the not-yet-full *tail* (fewer than *B* = 64 tokens) on the GPU and cuts full "
           "blocks from it. A block is immutable once formed, which allows each block to hold up to three physical "
           "copies: fp16 on the GPU (hot), fp16 in a per-layer pinned host buffer (warm) and INT4 in an append-only "
           "file (cold). The block's *tier* is the fastest copy that exists. Demoting a block whose lower-tier copy "
           "already exists frees GPU memory without any transfer, and the cold copy is written at most once. Per-block "
           "metadata - the channel-wise key maxima and minima, an exponential moving average (EMA) of its attention "
           "score, last-use step and use count - stays on the GPU or host (about 1.6% of the block size).")
    d.para("Cold blocks use asymmetric group-wise INT4 quantization along the head dimension with group size *g* = 32 "
           "and fp16 scale and minimum per group (5 bits per value):", indent=True)
    eq(d, "EQ_Q")
    d.para("where *m*g and *M*g are the group minimum and maximum. Dequantization runs on the GPU after the packed "
           "codes are read, so storage and PCIe carry 3.2x fewer bytes than fp16.", indent=False)
    d.subsection("Lossless mode")
    d.para("In lossless mode each layer's `update` call returns the layer's complete key/value tensors in token order. "
           "Hot blocks are copied on the device and warm blocks are copied host-to-device; consecutive blocks of the "
           "same tier are coalesced into one copy. Because every non-hot block crosses PCIe at every step regardless of "
           "which blocks are hot, the hot set is chosen for contiguity (the attention-sink block plus the most recent "
           "blocks), so the warm remainder is a single transfer. Optionally the next layer's gather is issued on a "
           "side CUDA stream while the current layer computes. The returned tensors are transient: after attention "
           "only the hot blocks, the tail and the metadata remain on the GPU. Prefill is processed in 1,024-token "
           "chunks through the same path, so its peak memory is also bounded.")
    d.subsection("Sparse mode")
    d.para("For a decode step with query *q* (captured by a forward pre-hook that recomputes the last token's "
           "rotary-embedded query [29]), VAKV scores each block with the Quest upper bound of its attention logit [20]:")
    eq(d, "EQ_BOUND")
    d.para("taking the maximum over query heads *h*, with grouped-query heads mapped to their KV head [25]. The "
           "bound is min-max normalised to â_i and combined into a utility", indent=False)
    eq(d, "EQ_UTIL")
    d.para("where Δt_i is the number of steps since the block was last attended, *f*_i its use count, *R* the "
           "rebalance interval and 𝒮 the attention-sink blocks. The attended set is", indent=False)
    eq(d, "EQ_SEL")
    d.para("the sink blocks 𝒮, the most recent blocks ℛ_t and the top-*k* remaining blocks by *U*, filling a fixed "
           "budget of β tokens; the tail is always included. Since keys already carry their rotary positions and the "
           "single-query decode mask is all ones, the selected blocks are gathered in tier order: all hot blocks with "
           "one concatenation and all warm blocks with one host-side index-select into a pinned staging buffer followed "
           "by one transfer. A cold block that is selected is read, dequantized on the GPU and inserted into the warm "
           "tier (cache fill). Prefill is always exact, and demotion to the cold tier is deferred until decoding "
           "starts, so INT4 storage never affects the prompt encoding.", indent=False)
    d.subsection("Placement")
    d.para("Every *R* = 8 decode steps (and after every prefill chunk) each layer ranks its blocks by *U* computed with "
           "the EMA of â instead of the current value, keeps the top *H*/*B* blocks hot, the next *W*/*B* warm and the "
           "rest cold, applying demotions before promotions so that the hot budget is never exceeded. Algorithm 1 "
           "summarises one decode step of a layer.")
    d.algorithm("Algorithm 1: VAKV update for layer ℓ at decode step t", [
        "**Input:** new key/value k_t, v_t; query q_ℓ from the hook",
        "append (k_t, v_t) to the GPU tail",
        "**if** mode = sparse **and** #blocks > β/B **then**",
        "  a ← QuestBound(q_ℓ, k^max, k^min);  â ← minmax(a)",
        "  EMA ← γ·EMA + (1−γ)·â",
        "  𝒜 ← sinks ∪ recent ∪ top-k(U(â))",
        "  K, V ← gather_by_tier(𝒜) ∥ tail",
        "**else**",
        "  K, V ← gather_in_order(all blocks) ∥ tail",
        "**end if**",
        "update last-use and use count of the attended blocks",
        "cut full blocks from the tail; new blocks start hot",
        "**if** ℓ is the last layer **and** t mod R = 0 **then** Rebalance(EMA)",
        "**return** K, V",
    ])


def implementation(d):
    d.section("Implementation")
    d.para("VAKV is implemented in about 900 lines of Python on PyTorch [33] and Hugging Face Transformers [32] as a "
           "subclass of `transformers.Cache`, so it works with unmodified model code: the attention module calls "
           "`cache.update(k, v, layer)` and receives the tensors to attend to. The mask size reported to the model "
           "(`get_mask_sizes`) equals the sparse budget during sparse decode steps, while the sequence length used "
           "for position ids remains the true context length. The cold tier is a single append-only file read with "
           "positioned reads. The same cache backs the project's FastAPI/React dashboard, which streams the measured "
           "tier sizes and hit counts during chat. A harness performs chunked prefill with `logits_to_keep = 1` (so "
           "the 151K-entry vocabulary projection is computed only for the last token) followed by greedy decoding, "
           "synchronising the GPU before every timestamp. All code, raw JSONL logs and the scripts that produce every "
           "table and figure in this paper are released with the project.")


def setup(d, R):
    d.section("Experimental Setup")
    d.table("Hardware and software", ["Component", "Specification"], R["env_rows"], col_widths=[1.0, 2.3])
    d.para("**Models.** Qwen2.5-0.5B-Instruct (24 layers, 2 KV heads, *d* = 64) and Qwen2.5-1.5B-Instruct (28 layers, "
           "2 KV heads, *d* = 128) [31] in fp16 with PyTorch SDPA attention. With 1.5B the weights alone occupy about "
           "2.9 GiB of the 4 GiB GPU.")
    d.para("**Workloads.** (i) *Long code*: real Python source of the Transformers library (modeling, cache and "
           "generation modules) truncated to the target length, followed by an instruction to explain the code; used "
           "for fidelity and scaling. (ii) *Passkey retrieval* [26]: a 5-digit key hidden at depth 10-90% in repeated "
           "filler text. (iii) *Multi-key needle* (RULER-style [27]): 16 key-value sentences with 7-digit values spread "
           "through the filler, one queried; a distractor-heavy task in which recency cannot locate the answer. "
           "Accuracy is exact match of the requested number within 16 greedy tokens, over 5 depths (one seed) per "
           "context length.")
    d.para("**Methods.** *Full-GPU*: `DynamicCache`. *HF offload*: `DynamicCache(offloading=True)`, which moves whole "
           "layers to the CPU and prefetches the next layer. *VAKV-L*: lossless mode, *H* = 1,024 tokens/layer hot, next-layer prefetch on. "
           "*VAKV-S*: sparse mode with β = 2,048 attended tokens, *H* = 1,024, *W* = 4,096, INT4 cold tier, one sink "
           "block and four recent blocks, weights (w_a, w_r, w_f, w_p) = (0.45, 0.35, 0.10, 0.10). Ablations replace "
           "the utility with the attention bound only (Quest-style), with recency and frequency only, with a sink plus "
           "most-recent window (StreamingLLM-style), or store the cold tier in fp16. Each latency entry is one run of 32 "
           "decode steps (we report the median step); in an earlier sweep with 3 runs per point, runs "
           "at 4K-8K tokens varied by at most 15%, but near the memory limit by up to 2.7x, so single long-context "
           "entries should be read as indicative. Peak memory is `torch.cuda.max_memory_allocated` including the model "
           "weights; we also record the allocator's reserved peak.")


# ----------------------------------------------------------------------------- result helpers
def num(x):
    try:
        return float(str(x).replace(",", ""))
    except ValueError:
        return None


def scaling_view():
    t = T("table_scaling")
    rows = {}
    for r in t["rows"]:
        rows[(int(r[0]), r[1])] = dict(zip(t["header"], r))
    ctxs = sorted({k[0] for k in rows})
    return t, rows, ctxs


M_FULL, M_OFF, M_L, M_S = "Full-GPU (DynamicCache)", "HF layer offload", "VAKV-L (lossless)", "VAKV-S (utility)"


def kv_mb(ctx):  # analytic fp16 KV size for Qwen2.5-1.5B, Eq. (1)
    return 2 * 28 * 2 * 128 * ctx * 2 / 2**20


def env_rows():
    return [
        ["GPU", f"{ENV['gpu']}, {ENV['gpu_mem_mb'] / 1024:.0f} GB GDDR6 (WDDM driver)"],
        ["CPU", "Intel Core i5-12450H (8 cores, 12 threads)"],
        ["Host memory", f"{round(ENV['host_ram_gb'])} GB DDR4"],
        ["Storage (cold tier)", "WD PC SN810 512 GB NVMe SSD"],
        ["Software", f"Windows 11, Python {ENV['python']}, PyTorch {ENV['torch']}, CUDA {ENV['cuda']}, "
                     f"Transformers {ENV['transformers']}"],
    ]


def results_data():
    """Collect every number quoted in the text from the generated tables."""
    R = {}
    t, rows, ctxs = scaling_view()
    R["scaling"] = (t, rows, ctxs)
    big = max(ctxs)
    f, s, l, o = (rows.get((big, m), {}) for m in (M_FULL, M_S, M_L, M_OFF))
    small = min(ctxs)
    fs, ss, ls = (rows.get((small, m), {}) for m in (M_FULL, M_S, M_L))
    R.update(
        big=big, small=small,
        full_peak_big=num(f.get("Peak GPU (MB)")), full_tpot_big=num(f.get("TPOT (ms)")), full_ttft_big=num(f.get("TTFT (s)")),
        s_peak_big=num(s.get("Peak GPU (MB)")), s_tpot_big=num(s.get("TPOT (ms)")), s_ttft_big=num(s.get("TTFT (s)")),
        l_peak_big=num(l.get("Peak GPU (MB)")), l_tpot_big=num(l.get("TPOT (ms)")),
        o_peak_big=num(o.get("Peak GPU (MB)")), o_tpot_big=num(o.get("TPOT (ms)")),
        s_hot_big=num(s.get("Hot KV (MB)")), s_warm_big=num(s.get("Warm KV (MB)")), s_cold_big=num(s.get("Cold KV (MB)")),
        l_hot_big=num(l.get("Hot KV (MB)")), l_warm_big=num(l.get("Warm KV (MB)")),
        full_tpot_small=num(fs.get("TPOT (ms)")), s_tpot_small=num(ss.get("TPOT (ms)")), l_tpot_small=num(ls.get("TPOT (ms)")),
        full_ttft_small=num(fs.get("TTFT (s)")), s_ttft_small=num(ss.get("TTFT (s)")),
        s_tpots=[num(rows[(c, M_S)]["TPOT (ms)"]) for c in ctxs if (c, M_S) in rows],
    )
    # first context at which the full cache exceeds physical VRAM
    over = [c for c in ctxs if num(rows.get((c, M_FULL), {}).get("Peak GPU (MB)")) and
            num(rows[(c, M_FULL)]["Peak GPU (MB)"]) > ENV["gpu_mem_mb"]]
    R["full_over_ctx"] = min(over) if over else None
    R["fid"] = T("table_fidelity")
    R["fid_tf"] = T("table_fidelity_tf") if os.path.exists(os.path.join(TAB, "table_fidelity_tf.json")) else None
    R["acc"] = T("table_accuracy")
    R["budget"] = T("table_budget")
    R["hit"] = T("table_hit_ratio")
    R["hot"] = T("table_hot_budget") if os.path.exists(os.path.join(TAB, "table_hot_budget.json")) else None
    R["env_rows"] = env_rows()
    R["intro_summary"] = (
        f"On a 4 GB laptop GPU, VAKV's sparse mode keeps Qwen2.5-1.5B decoding at "
        f"{min(R['s_tpots']):.0f}-{max(R['s_tpots']):.0f} ms per token from {small // 1000}K to {big // 1000}K tokens "
        f"while the full-GPU cache, which exceeds physical memory at {big // 1000}K ({R['full_peak_big']:,.0f} MB), "
        f"slows to {R['full_tpot_big'] / 1000:.1f} s per token; on passkey and multi-key retrieval up to 16K tokens it "
        f"matches the full cache's accuracy. The lossless mode is bit-exact. Both modes cost latency at short "
        f"contexts, and the scoring terms beyond the attention bound brought no measurable accuracy gain - we report "
        f"these negative results alongside the positive ones.")
    return R


def results(d, R):
    d.section("Results")
    # ---------------------------------------------------------------- fidelity
    d.subsection("Output fidelity")
    fid = R["fid"]
    lossless = [r for r in fid["rows"] if r[2] == "VAKV-L (lossless)"]
    exact = all(r[3] == "100.0" and float(r[5]) == 0.0 for r in lossless)
    d.para(f"Across both models and {len(lossless)} model/context configurations (2K-8K tokens, 64 greedy tokens), "
           f"VAKV-L produced {'identical tokens and bit-identical logits (max |Δlogit| = 0)' if exact else 'the results in Table II'} "
           f"relative to the full-GPU cache, as expected from an order-preserving gather of unmodified fp16 blocks. "
           f"The lossy methods were compared under teacher forcing - each decodes the full cache's continuation and "
           f"the next-token distributions are compared step by step (Table II).")
    tf = R["fid_tf"]
    if tf:
        rows = tf["rows"]
        cfgs = []
        for r in rows:
            c = (r[0], int(r[1]))
            if c not in cfgs:
                cfgs.append(c)
        meths = []
        for r in rows:
            if r[2] not in meths:
                meths.append(r[2])
        cell = {(r[0], int(r[1]), r[2]): f"{float(r[3]):.1f} / {float(r[4]):.3f}" for r in rows}
        d.table("Teacher-forced agreement with the full-GPU cache over 64 steps of the long-code prompt: "
                "top-1 agreement (%) / mean KL divergence (nats)",
                ["Method"] + [f"{m.replace('Qwen2.5-', '')} {c // 1000}K" for m, c in cfgs],
                [[m] + [cell.get((a, c, m), "--") for a, c in cfgs] for m in meths],
                col_widths=[1.05] + [0.6] * len(cfgs), size=7)

        def avg(m, col):
            v = [float(r[col]) for r in rows if r[2] == m]
            return sum(v) / len(v) if v else float("nan")
        d.para(f"Averaged over these settings, VAKV-S agrees with the full cache's top-1 token in "
               f"{avg(M_S, 3):.1f}% of steps (mean KL {avg(M_S, 4):.3f} nats), attention-only selection in "
               f"{avg('Attention-only', 3):.1f}%, recency-only in {avg('Recency-only', 3):.1f}% and sink+window in "
               f"{avg('Sink+window', 3):.1f}%. " + (f"Storing the cold tier in INT4 instead of fp16 left top-1 agreement unchanged "
               f"({avg(M_S, 3):.1f}% in both cases). " if abs(avg('VAKV-S (fp16 cold)', 3) - avg(M_S, 3)) < 0.05 else
               f"Storing the cold tier in INT4 instead of fp16 changes top-1 agreement from "
               f"{avg('VAKV-S (fp16 cold)', 3):.1f}% to {avg(M_S, 3):.1f}%. ") + f"On this open-ended code-explanation "
               f"prompt every sparse method perturbs the distribution; the retrieval results below show where this "
               f"matters for task accuracy.")
    # ---------------------------------------------------------------- scaling
    d.subsection("Memory and latency versus context length")
    d.figure(os.path.join(FIG, "fig_scaling.png"), "Qwen2.5-1.5B on the RTX 3050 (4 GB): peak allocated GPU memory "
             "(left; red line = physical VRAM), time to first token (middle) and median decode time per output token "
             "(right, log scale). The full cache exceeds physical memory and is served through the driver's "
             "system-memory fallback rather than failing.", wide=True)
    t, rows, ctxs = R["scaling"]
    d.table("Memory and latency vs. context (Qwen2.5-1.5B). Hot/warm/cold give the KV bytes in each tier",
            ["Ctx", "Method", "Peak GPU (MB)", "TTFT (s)", "TPOT (ms)", "Hot", "Warm", "Cold"],
            [[f"{r[0] // 1000}K" if isinstance(r[0], int) else r[0]] + r[1:] for r in t["rows"]],
            col_widths=[0.4, 1.5, 0.75, 0.6, 0.65, 0.45, 0.5, 0.45], wide=True, size=7)
    fo = R["full_over_ctx"]
    d.para(f"Table III and Fig. 2 show the effect of the 4 GB limit. The weights occupy about 2.9 GiB, leaving a few "
           f"hundred megabytes for the cache and activations. The full cache grows by {kv_mb(1024):.0f} MB per 1K tokens"
           + (f" and exceeds physical VRAM from {fo // 1000}K tokens" if fo else "")
           + f"; Windows' WDDM driver then backs the excess with host memory instead of raising an out-of-memory "
           f"error, and at {R['big'] // 1000}K tokens decoding takes {R['full_tpot_big'] / 1000:.2f} s per token "
           f"(peak {R['full_peak_big']:,.0f} MB). VAKV-S holds peak GPU memory at {R['s_peak_big']:,.0f} MB at "
           f"{R['big'] // 1000}K tokens, with {R['s_hot_big']:.0f} MB of KV on the GPU, {R['s_warm_big']:.0f} MB "
           f"in host DRAM and {R['s_cold_big']:.0f} MB in INT4 on the SSD (an fp16 cache would need "
           f"{kv_mb(R['big']):.0f} MB), and its decode latency stays between {min(R['s_tpots']):.0f} and "
           f"{max(R['s_tpots']):.0f} ms per token across all lengths - "
           f"{R['full_tpot_big'] / R['s_tpot_big']:.0f}x faster than the full cache at {R['big'] // 1000}K.")
    lo = [(c, num(rows[(c, M_L)]["TPOT (ms)"]), num(rows[(c, M_OFF)]["TPOT (ms)"])) for c in ctxs
          if c >= 16000 and (c, M_L) in rows and (c, M_OFF) in rows]
    d.para(f"VAKV-L keeps only {R['l_hot_big']:.0f} MB of KV resident at {R['big'] // 1000}K tokens and moves the "
           f"remaining {R['l_warm_big']:.0f} MB across PCIe for every generated token. From 16K tokens it decodes "
           f"faster than Hugging Face layer offloading ("
           + ", ".join(f"{l:,.0f} vs. {o:,.0f} ms at {c // 1000}K" for c, l, o in lo)
           + f"), the gain coming from coalesced per-tier copies, while producing bit-identical outputs; its peak "
           f"memory at {R['big'] // 1000}K is {R['l_peak_big']:,.0f} vs. {R['o_peak_big']:,.0f} MB. Exact attention "
           f"nonetheless remains bandwidth-bound: at {R['big'] // 1000}K tokens VAKV-L is "
           f"{R['l_tpot_big'] / R['s_tpot_big']:.0f}x slower than VAKV-S, which moves only the selected blocks. "
           f"For all methods the harness releases the allocator's cached prefill memory before decoding; without "
           f"this step the offloading methods' cached-but-free blocks also triggered the driver's fallback. Prefill "
           f"time is similar for all three offloading methods, since prefill is exact and processes the prompt in "
           f"1,024-token chunks; at {R['big'] // 1000}K tokens VAKV-S needs {R['s_ttft_big']:.0f} s versus "
           f"{R['full_ttft_big']:.0f} s for the full cache. At short contexts VAKV is slower: at "
           f"{R['small'] // 1000}K tokens VAKV-S decodes at {R['s_tpot_small']:.0f} ms and VAKV-L at "
           f"{R['l_tpot_small']:.0f} ms per token versus {R['full_tpot_small']:.0f} ms for the full cache, the cost "
           f"of per-layer Python bookkeeping, scoring and gathering.")
    # ---------------------------------------------------------------- accuracy
    d.subsection("Retrieval accuracy")
    acc = R["acc"]
    d.table("Retrieval accuracy (%) with Qwen2.5-1.5B; n trials per cell (5 needle depths)",
            ["Task", "Ctx", "n", "Full", "VAKV-S", "VAKV-S fp16", "Attn-only", "Recency", "Window"],
            acc["rows"], col_widths=[0.7, 0.45, 0.3, 0.55, 0.65, 0.8, 0.7, 0.65, 0.65], wide=True)
    d.figure(os.path.join(FIG, "fig_accuracy.png"), "Retrieval accuracy by method and context length.", wide=True)

    def col(name):
        i = acc["header"].index(name)
        return [num(r[i]) for r in acc["rows"] if num(r[i]) is not None]
    s, w, rc, full = col(M_S), col("Sink+window"), col("Recency-only"), col(M_FULL)
    d.para(f"Table IV reports exact-match accuracy. With a 2,048-token budget - 13% of a 16K context - VAKV-S "
           f"answered {sum(s) / len(s):.0f}% of the passkey and multi-key queries correctly on average, the same as the "
           f"full cache ({sum(full) / len(full):.0f}%). Policies that ignore the query fail: sink+window averages "
           f"{sum(w) / len(w):.0f}% and recency-only selection {sum(rc) / len(rc):.0f}%, because the needle is far from "
           f"the end of the context; their successes are set purely by needle position (window succeeds only for needles near the end, recency-only only for needles at depth 0.1-0.3), which is why the two tasks give identical rows. Attention-only selection matches VAKV-S, and keeping the cold tier in fp16 "
           f"instead of INT4 makes no difference on these tasks, because the answer-bearing block is selected and "
           f"therefore served from the warm or hot tier after its first access. VAKV-L is omitted: its outputs are "
           f"bit-identical to the full cache (Section VI-A), so its accuracy is the same.")
    hits = R["hit"]["rows"]
    hs = [num(r[2]) for r in hits if r[1] == M_S]
    d.para(f"The hot-tier hit ratio of VAKV-S - the fraction of attended blocks found on the GPU - is "
           f"{min(hs):.0f}-{max(hs):.0f}% on these tasks: with a 1,024-token hot budget and a 2,048-token attention "
           f"budget at least half of every step's blocks must come from host memory, and the selected set shifts as "
           f"the answer is generated. On a larger GPU, raising the hot budget would trade GPU "
           f"memory for fewer transfers; on this one it did not pay off (Section VI-D).")
    # ---------------------------------------------------------------- ablations
    d.subsection("Ablations")
    b = R["budget"]["rows"]

    def bacc(budget, sel):
        for r in b:
            if int(r[0]) == budget and r[1] == sel:
                return num(r[2])
    budgets = sorted({int(r[0]) for r in b})
    d.figure(os.path.join(FIG, "fig_budget.png"), "Multi-key accuracy at 16K tokens versus attention budget "
             "(utility and attention-only selection coincide at every budget).")
    d.para("**Attention budget.** Fig. 4 varies β on the 16K multi-key task (5 depths). Utility and attention-only "
           f"selection reach {bacc(1024, 'utility'):.0f}% from β = 1,024 tokens (6.6% of the context) and "
           f"{bacc(budgets[0], 'utility'):.0f}% at β = {budgets[0]}; sink+window stays at or below "
           f"{max(bacc(x, 'window') for x in budgets):.0f}% at every budget. Across budgets the recency, frequency and "
           f"sink terms did not change accuracy relative to the attention bound alone; in our experiments the "
           f"attention term carries the selection, and the other terms affect only which blocks stay hot.")
    if R["hot"]:
        h = R["hot"]["rows"]
        d.table("Lossless mode at 16K: hot budget and prefetching", R["hot"]["header"], h,
                col_widths=[0.75, 0.6, 0.65, 0.75, 0.8])
        hv = [(num(r[2]), num(r[4])) for r in h]
        fast = [t for t, res in hv if res < 3900]
        slow = [t for t, res in hv if res >= 4000]
        best = min(h, key=lambda r: num(r[2]))
        d.para(f"**Hot budget and prefetching.** Table V varies the hot budget of VAKV-L at 16K tokens (one run "
               f"each). Neither knob helped on this GPU. The fastest setting was a hot budget of {best[0]} tokens "
               f"without prefetching ({num(best[2]):.0f} ms per token); larger hot budgets and prefetching both raise "
               f"the memory the allocator reserves - prefetching keeps a second layer's gathered tensors alive - and "
               f"decode latency follows reserved memory rather than allocated memory: runs that reserved less than "
               f"about 3.9 GB decoded in {min(fast):.0f}-{max(fast):.0f} ms, while runs that reserved more than "
               f"4.0 GB took {min(slow) / 1000:.1f}-{max(slow) / 1000:.1f} s because the driver spilled to host "
               f"memory. The same effect explains why the scaling run of the default configuration (hot budget 1,024, "
               f"prefetch on) was fast while its repetition here was not: its reserved peak differed by a few hundred "
               f"megabytes. On a 4 GB GPU the margin to physical memory, not transfer overlap, dominates, so the "
               f"lossless mode should be run with a small hot budget and prefetching disabled.")


def discussion(d, R):
    d.section("Discussion and Limitations")
    d.para("**When VAKV helps.** VAKV is useful when the KV cache, not the weights, pushes a model past device "
           "memory - the regime of small GPUs and long contexts. There the sparse mode turns a context that thrashes "
           "the memory system into one that decodes at short-context speed, while keeping every token recoverable "
           "from host memory or storage, unlike eviction methods [15]-[19]. When the cache fits, the full-GPU cache "
           "is faster, and VAKV should not be used.")
    d.para("**Limitations.** (1) All measurements come from one laptop GPU under the Windows WDDM driver, whose "
           "system-memory fallback shapes the baseline's behaviour; on Linux the full cache would fail with an "
           "out-of-memory error instead. (2) Only two models of one family (Qwen2.5, grouped-query attention) and "
           "batch size 1 were evaluated. (3) Retrieval is measured on synthetic passkey and multi-key tasks with 5 "
           "trials per cell; broader suites such as LongBench [28] and RULER [27] and more seeds are needed for "
           "tighter estimates. (4) The implementation is pure Python on top of PyTorch; its per-layer overheads "
           "dominate at short contexts, and a fused gather/attention kernel (e.g., FlashAttention-style paged "
           "attention [30], [3]) would remove the transient per-layer gathered tensors. (5) Prefill is exact and "
           "therefore still quadratic; VAKV bounds memory during prefill but not its compute time. (6) The utility "
           "weights were fixed a priori, and our ablations found no accuracy benefit from the non-attention terms. "
           "(7) Near the physical memory limit, latency depends on the allocator's reserved memory, so single runs "
           "of the same configuration can differ several-fold; we report every run rather than tuning for the best.")


def conclusion(d, R):
    d.section("Conclusion")
    d.para(f"VAKV virtualizes the KV cache of Hugging Face models over GPU, host DRAM and INT4-on-NVMe tiers with "
           f"write-once block copies, and offers an exact and a query-aware sparse decode mode over the same store. "
           f"On a 4 GB RTX 3050 with Qwen2.5-1.5B, the sparse mode decoded {R['big'] // 1000}K-token contexts at "
           f"{R['s_tpot_big']:.0f} ms per token with {R['s_peak_big']:,.0f} MB of peak GPU memory, versus "
           f"{R['full_tpot_big'] / 1000:.1f} s for the full cache, and matched its passkey and multi-key accuracy up to "
           f"16K tokens. The lossless mode reproduced the full cache's outputs bit for bit and decoded "
           f"{R['big'] // 1000}K-token contexts at {R['l_tpot_big']:,.0f} ms per token, faster than Hugging Face "
           f"layer offloading ({R['o_tpot_big']:,.0f} ms). Future work includes a "
           f"fused CUDA gather-and-attend kernel, evaluation on Linux and larger GPUs, broader long-context "
           f"benchmarks, and learning the placement policy from access traces. The code, raw logs and the scripts "
           f"that generate every table and figure are released with the project.")


# ----------------------------------------------------------------------------- references (order = citation numbers)
def references():
    import re as _re
    bib = open(os.path.join(HERE, "references.bib"), encoding="utf-8").read()
    out = []
    for e in _re.findall(r"@\w+\{[^@]+", bib):
        g = lambda k: (_re.search(k + r"\s*=\s*\{(.+?)\},?\s*\n", e, _re.S) or [None, ""])[1]
        clean = lambda x: _re.sub(r"[{}]", "", x.replace(r"{\L}", "Ł").replace(r"{\'e}", "é").replace(r"{\'o}", "ó")
                                  .replace("$_2$", "2").replace("--", "–").replace("\\", ""))
        authors = [a.strip() for a in clean(g("author")).split(" and ")]
        names = []
        for a in authors:
            if a == "others":
                names.append("et al.")
                continue
            if "," in a:
                last, first = [x.strip() for x in a.split(",", 1)]
                initials = " ".join(p[0] + "." for p in first.replace("-", " ").split())
                names.append(f"{initials} {last}")
            else:
                names.append(a)
        if len(names) > 6 and "et al." not in names:
            names = names[:3] + ["et al."]
        auth = ", ".join(n for n in names if n != "et al.") + (" et al." if "et al." in names else "")
        venue = clean(g("booktitle") or g("journal"))
        extra = clean(g("note"))
        s = f'{auth}, "{clean(g("title"))}," *{venue}*, {g("year")}'
        if g("pages"):
            s += f", pp. {g('pages').replace('--', '-')}"
        if extra:
            s += f", {extra}"
        out.append(s + ".")
    return out


def abstract_text(R):
    return (f"The key-value (KV) cache of a transformer grows linearly with context length and, on consumer GPUs, "
            f"becomes the factor that limits how long a context a model can serve. We present VAKV, a drop-in KV cache "
            f"for Hugging Face Transformers that splits each layer's cache into 64-token blocks and places them in "
            f"three tiers - GPU memory, pinned host DRAM and an INT4-quantized file on NVMe - using write-once backing "
            f"copies so that no token is ever discarded. VAKV offers a lossless mode, which gathers blocks just in "
            f"time and is bit-exact with the standard cache, and a sparse mode, which attends to a fixed token budget "
            f"chosen by a utility score built on a query-aware attention bound. On an RTX 3050 Laptop GPU with 4 GB of "
            f"memory running Qwen2.5-1.5B, the full cache exceeds device memory at long contexts and slows to "
            f"{R['full_tpot_big'] / 1000:.1f} s per token at {R['big'] // 1000}K tokens, while VAKV's sparse mode decodes "
            f"at {min(R['s_tpots']):.0f}-{max(R['s_tpots']):.0f} ms per token from {R['small'] // 1000}K to "
            f"{R['big'] // 1000}K tokens with {R['s_peak_big']:,.0f} MB peak GPU memory, and matches the full cache's "
            f"accuracy on passkey and multi-key retrieval up to 16K tokens with a 2,048-token budget. The lossless mode "
            f"decodes {R['big'] // 1000}K-token contexts at {R['l_tpot_big']:,.0f} ms per token, faster than Hugging "
            f"Face layer offloading ({R['o_tpot_big']:,.0f} ms). We also report where VAKV does not help: it is slower "
            f"than the standard cache when the cache fits in memory, prefetching and larger hot budgets did not pay "
            f"off on a 4 GB GPU, and the non-attention scoring terms gave no measurable accuracy gain.")


def build(kind):
    from latex_ieee import LatexDoc
    R = results_data()
    d = LatexDoc() if kind == "tex" else IEEEDoc()
    d.title(TITLE, AUTHORS)
    d.abstract(abstract_text(R), KEYWORDS)
    intro(d, R)
    related(d)
    design(d)
    implementation(d)
    setup(d, R)
    results(d, R)
    discussion(d, R)
    conclusion(d, R)
    d.references(references())
    return d


if __name__ == "__main__":
    out_docx = os.path.join(HERE, "VAKV_IEEE_Paper.docx")
    out_pdf = os.path.join(HERE, "VAKV_IEEE_Paper.pdf")
    build("docx").save(out_docx)
    build("tex").save(os.path.join(HERE, "VAKV_IEEE_Paper.tex"))
    ps = (f"$w = New-Object -ComObject Word.Application; $w.Visible = $false; "
          f"$d = $w.Documents.Open('{out_docx}', $false, $true); $d.SaveAs([ref]'{out_pdf}', [ref]17); "
          f"$d.Close([ref]0); $w.Quit()")
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)
    print("wrote", out_docx, out_pdf)
