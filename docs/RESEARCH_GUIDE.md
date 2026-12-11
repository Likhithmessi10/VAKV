# VAKV Research Guide

How the paper's results are produced, and the rules they follow.

## Integrity rules

- Every number in the paper is computed at build time from the raw logs in `research/experiments/results/*.jsonl`, through the tables in `research/paper/tables/`. Nothing is typed in by hand.
- Negative results are reported as measured (VAKV is slower than the standard cache at short contexts, and prefetching did not help on a 4 GB GPU).
- The dashboard benchmarks in `backend/app/benchmarks/` are placement simulations: they run no model, so they report no accuracy or latency.
- Data from runs made before the allocator fix (`torch.cuda.empty_cache()` between prefill and decode, applied to every method) is kept in `results/superseded_before_cache_fix/` and is not used in the paper.

## Method (as implemented in `backend/app/core/vakv/cache.py`)

1. **KV memory:** M_KV = 2 · L · h_kv · d · n · s, which is 28 KiB per token for Qwen2.5-1.5B in fp16.
2. **INT4 cold tier:** asymmetric, group size 32 along the head dimension, with an fp16 scale and minimum per group (5 bits per value, 3.2× smaller than fp16).
3. **Attention bound (Quest):** a_i = max over heads of Σ_j max(q_j·kmax_ij, q_j·kmin_ij). The query is captured by a forward pre-hook.
4. **Utility:** U_i = 0.45·â_i + 0.35/(1 + Δt_i/R) + 0.10·log(1+f_i)/log(1+f_max) + 0.10·[sink].
   - Δt is counted in decode steps.
   - R = 8 is the rebalance interval.
5. **Sparse selection:** sink blocks ∪ the 4 most recent blocks ∪ the top-k blocks by U, up to a budget β = 2,048 tokens.
6. **Placement:** every R steps, blocks are ranked by U computed with the EMA of â.
   - The top H/B blocks stay hot and the next W/B are warm; the rest go cold.
   - Demotions are applied before promotions.
   - Cold demotion is deferred until decoding starts, so prefill is always exact.

## Experiments (`research/experiments/run_experiments.py`)

| Name | What it measures |
|---|---|
| `fidelity` | Free-running tokens and max \|Δlogit\| vs. `DynamicCache` (lossless mode) |
| `fidelity_tf` | Teacher-forced top-1 agreement and KL for the sparse variants |
| `scaling` | Peak memory, TTFT and TPOT from 4K to 32K tokens for 4 methods |
| `accuracy` | Passkey and 16-key multi-key retrieval at 4K/8K/16K, 5 needle depths |
| `ablation` | Attention budget × selection policy at 16K |
| `ablation_hot` | Hot budget × prefetch, lossless mode at 16K |

Then run `make_figures.py` to build the tables and figures, and `research/paper/build_paper.py` to build the DOCX, the PDF (exported through MS Word) and the LaTeX.
