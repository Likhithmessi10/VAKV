# VAKV Research Guide: IEEE Paper Generation & Methodology

This document outlines the research principles, mathematical formulations, and empirical integrity standards enforced by the VAKV platform.

## 0% Fabrication Rule

> [!IMPORTANT]
> The VAKV platform enforces strict scientific reproducibility. **No experimental numbers, tables, graphs, or performance claims are ever fabricated.** Every paragraph, table row, and chart in generated IEEE paper drafts is dynamically derived from database-backed benchmark execution runs.

---

## Implemented Mathematical Models

### 1. Linear KV Cache Memory Growth Model
$$M_{KV} = 2 \cdot b \cdot l \cdot h \cdot d_{head} \cdot p$$

- $b$: Batch size
- $l$: Context sequence length (tokens)
- $h$: Layer count
- $d_{head}$: Attention head dimension
- $p$: Numerical precision bytes (2 bytes for FP16, 0.5 bytes for INT4)

### 2. Attention-Guided Utility Score
$$U(B_i) = w_{attn} \cdot S_{attn}(B_i) + w_{recency} \cdot \frac{1}{1 + \Delta t_i} + w_{freq} \cdot \log(1 + f_i) + w_{prefix} \cdot \mathbf{1}_{prefix}(B_i)$$

- $S_{attn}(B_i)$: Multi-head attention weight allocated to KV block $B_i$
- $\Delta t_i$: Time elapsed since last access (seconds)
- $f_i$: Cumulative access count
- $\mathbf{1}_{prefix}(B_i)$: Immutable system prompt indicator flag (1 if prefix, 0 otherwise)

### 3. PCIe & NVMe Page Transfer Latency Model
$$L_{PCIe} = \frac{S_{block} \cdot R_{comp}}{B_{PCIe}} + \tau_{overhead}$$

- $S_{block}$: Block size in megabytes
- $R_{comp}$: Compression ratio (0.25 for 4-bit INT4 quantization)
- $B_{PCIe}$: Hardware bus bandwidth (31.5 GB/s for PCIe Gen4 x16, 7.0 GB/s for Gen4 NVMe)
- $\tau_{overhead}$: Bus transfer overhead delay (~5 $\mu$s PCIe, ~20 $\mu$s NVMe)

---

## IEEE Paper Draft Structure

Every generated draft contains the following mandatory sections:
1. Title
2. Abstract
3. Keywords
4. Introduction
5. Related Work
6. Dedicated Equations Section
7. Architecture & Algorithm
8. Experimental Setup (Table I: Hardware, Table II: Models, Table III: Hyperparameters)
9. Experimental Results (Table IV: Empirical Benchmark Results, Figure 1–6)
10. Discussion & Key Findings
11. Threats to Validity & Limitations
12. Future Work & Conclusion
13. References & BibTeX Placeholders

> [!NOTE]
> All paragraphs requiring qualitative human commentary are tagged with `[AUTHOR REVIEW REQUIRED]` to ensure researcher inspection prior to paper submission.
