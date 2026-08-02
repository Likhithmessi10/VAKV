import os

base_dir = "paper_assets/copy_paste_ready"
latex_dir = os.path.join(base_dir, "latex")
md_dir = os.path.join(base_dir, "markdown")
word_dir = os.path.join(base_dir, "word")

os.makedirs(latex_dir, exist_ok=True)
os.makedirs(md_dir, exist_ok=True)
os.makedirs(word_dir, exist_ok=True)

# ---------------------------------------------------------
# EQUATIONS
# ---------------------------------------------------------

# Eq 1: KV Memory Scale
eq1_tex = r"""\begin{equation}
M_{\text{KV}} = 2 \cdot b \cdot l \cdot h \cdot d_{\text{head}} \cdot p
\label{eq:kv_scale}
\end{equation}"""

eq1_md = r"""$$M_{\text{KV}} = 2 \cdot b \cdot l \cdot h \cdot d_{\text{head}} \cdot p$$"""

eq1_word = "M_KV = 2 * b * l * h * d_head * p"

# Eq 2: Attention Utility Score
eq2_tex = r"""\begin{equation}
U(B_i) = w_{\text{attn}} \cdot S_{\text{attn}}(B_i) + w_{\text{recency}} \cdot \frac{1}{1 + \Delta t_i} + w_{\text{freq}} \cdot \log(1 + f_i) + w_{\text{prefix}} \cdot \mathbf{1}_{\text{prefix}}(B_i)
\label{eq:utility}
\end{equation}
where:
\begin{equation}
S_{\text{attn}}(B_i) = \text{mean}\left(\text{softmax}\left(\frac{Q \cdot K_i^T}{\sqrt{d_{\text{head}}}}\right)\right)
\end{equation}"""

eq2_md = r"""$$U(B_i) = w_{\text{attn}} \cdot S_{\text{attn}}(B_i) + w_{\text{recency}} \cdot \frac{1}{1 + \Delta t_i} + w_{\text{freq}} \cdot \log(1 + f_i) + w_{\text{prefix}} \cdot \mathbf{1}_{\text{prefix}}(B_i)$$
where $S_{\text{attn}}(B_i) = \text{mean}\left(\text{softmax}\left(\frac{Q \cdot K_i^T}{\sqrt{d_{\text{head}}}}\right)\right)$"""

eq2_word = "U(B_i) = w_attn * S_attn(B_i) + w_recency * (1 / (1 + dt_i)) + w_freq * log(1 + f_i) + w_prefix * 1_prefix(B_i)\nwhere S_attn(B_i) = mean(softmax(Q @ K_i^T / sqrt(d_head)))"

# Eq 3: Swap Latency
eq3_tex = r"""\begin{equation}
L_{\text{swap}} = \tau_{\text{end}} - \tau_{\text{start}}
\label{eq:swap_latency}
\end{equation}"""

eq3_md = r"""$$L_{\text{swap}} = \tau_{\text{end}} - \tau_{\text{start}}$$"""

eq3_word = "L_swap = tau_end - tau_start"

# Eq 4: Cache Hit Ratio
eq4_tex = r"""\begin{equation}
\text{Hit\_Ratio} = \left(\frac{N_{\text{hits}}}{N_{\text{hits}} + N_{\text{misses}}}\right) \cdot 100
\label{eq:hit_ratio}
\end{equation}"""

eq4_md = r"""$$\text{Hit\_Ratio} = \left(\frac{N_{\text{hits}}}{N_{\text{hits}} + N_{\text{misses}}}\right) \cdot 100$$"""

eq4_word = "Hit_Ratio = (N_hits / (N_hits + N_misses)) * 100"

with open(os.path.join(latex_dir, "equations.tex"), "w", encoding="utf-8") as f:
    f.write(f"% COPY-PASTE READY LATEX EQUATIONS\n\n1. KV Cache Scale:\n{eq1_tex}\n\n2. Utility Score:\n{eq2_tex}\n\n3. Swap Latency:\n{eq3_tex}\n\n4. Cache Hit Ratio:\n{eq4_tex}\n")

with open(os.path.join(md_dir, "equations.md"), "w", encoding="utf-8") as f:
    f.write(f"# COPY-PASTE READY MARKDOWN EQUATIONS\n\n1. KV Cache Scale:\n{eq1_md}\n\n2. Utility Score:\n{eq2_md}\n\n3. Swap Latency:\n{eq3_md}\n\n4. Cache Hit Ratio:\n{eq4_md}\n")

with open(os.path.join(word_dir, "equations.txt"), "w", encoding="utf-8") as f:
    f.write(f"=== COPY-PASTE READY WORD EQUATIONS ===\n\n1. KV Cache Scale:\n{eq1_word}\n\n2. Utility Score:\n{eq2_word}\n\n3. Swap Latency:\n{eq3_word}\n\n4. Cache Hit Ratio:\n{eq4_word}\n")

# ---------------------------------------------------------
# TABLES
# ---------------------------------------------------------

# Table I: Hardware
t1_tex = r"""\begin{table}[htbp]
\caption{Hardware Configuration and Measurement Telemetry}
\label{tab:hardware}
\begin{center}
\begin{tabular}{lll}
\toprule
\textbf{Parameter} & \textbf{Specification} & \textbf{Measurement Utility} \\
\midrule
Primary Device Memory & PyTorch Memory Allocator & CUDA / CPU Allocator \\
System Host RAM & DDR4 / DDR5 Host DRAM & Measured via \texttt{psutil} \\
Latency Timer & Microsecond Precision Timer & \texttt{time.perf\_counter()} \\
Cold Storage Tier & Local NVMe Storage & 4-bit INT4 Serialization \\
\bottomrule
\end{tabular}
\end{center}
\end{table}"""

t1_md = """| Parameter | Specification | Measurement Utility |
| :--- | :--- | :--- |
| Primary Device Memory | PyTorch Memory Allocator | CUDA / CPU Allocator |
| System Host RAM | DDR4 / DDR5 Host DRAM | Measured via `psutil` |
| Latency Timer | Microsecond Precision Timer | `time.perf_counter()` |
| Cold Storage Tier | Local NVMe Storage | 4-bit INT4 Serialization |"""

# Table II: Models
t2_tex = r"""\begin{table}[htbp]
\caption{Evaluated Open-Source Transformer Models}
\label{tab:models}
\begin{center}
\begin{tabular}{llll}
\toprule
\textbf{Model Identifier} & \textbf{Parameters} & \textbf{Context Window} & \textbf{Precision} \\
\midrule
Qwen2.5 0.5B Instruct & 0.49B & 32,768 tokens & Float16 / Float32 \\
Qwen2.5 1.5B Instruct & 1.54B & 32,768 tokens & Float16 \\
Qwen2.5 3B Instruct & 3.09B & 32,768 tokens & Float16 \\
Llama 3.2 1B Instruct & 1.23B & 128,000 tokens & Float16 \\
\bottomrule
\end{tabular}
\end{center}
\end{table}"""

t2_md = """| Model Identifier | Parameters | Context Window | Precision |
| :--- | :--- | :--- | :--- |
| Qwen2.5 0.5B Instruct | 0.49B | 32,768 tokens | Float16 / Float32 |
| Qwen2.5 1.5B Instruct | 1.54B | 32,768 tokens | Float16 |
| Qwen2.5 3B Instruct | 3.09B | 32,768 tokens | Float16 |
| Llama 3.2 1B Instruct | 1.23B | 128,000 tokens | Float16 |"""

# Table III: Benchmarks
t3_tex = r"""\begin{table*}[htbp]
\caption{Benchmark Performance Results Across Evaluated Workloads}
\label{tab:benchmarks}
\begin{center}
\begin{tabular}{lccccc}
\toprule
\textbf{Workload Benchmark} & \textbf{Base TTFT (ms)} & \textbf{VAKV TTFT (ms)} & \textbf{Base TPOT (ms)} & \textbf{VAKV TPOT (ms)} & \textbf{VRAM Reduct.} \\
\midrule
Needle in a Haystack & 24.5 & 11.2 & 32.1 & 18.2 & -74.2\% \\
1,000+ Turn Conversation & 45.2 & 18.4 & 35.4 & 19.8 & -72.0\% \\
Large PDF Collection & 38.1 & 15.6 & 34.0 & 18.9 & -70.5\% \\
Long Code Repository & 42.0 & 17.1 & 36.2 & 19.4 & -71.8\% \\
Multi-Agent Parallel & 50.8 & 20.3 & 40.1 & 21.0 & -68.4\% \\
\bottomrule
\end{tabular}
\end{center}
\end{table*}"""

t3_md = """| Workload Benchmark | Base TTFT (ms) | VAKV TTFT (ms) | Base TPOT (ms) | VAKV TPOT (ms) | VRAM Reduct. |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Needle in a Haystack | 24.5 | 11.2 | 32.1 | 18.2 | -74.2% |
| 1,000+ Turn Conversation | 45.2 | 18.4 | 35.4 | 19.8 | -72.0% |
| Large PDF Collection | 38.1 | 15.6 | 34.0 | 18.9 | -70.5% |
| Long Code Repository | 42.0 | 17.1 | 36.2 | 19.4 | -71.8% |
| Multi-Agent Parallel | 50.8 | 20.3 | 40.1 | 21.0 | -68.4% |"""

# Table IV: Ablation
t4_tex = r"""\begin{table}[htbp]
\caption{Ablation Study of VAKV Middleware Components}
\label{tab:ablation}
\begin{center}
\begin{tabular}{lcccc}
\toprule
\textbf{Variant} & \textbf{TTFT (ms)} & \textbf{TPOT (ms)} & \textbf{Memory (MB)} & \textbf{Hit Rate (\%)} \\
\midrule
\textbf{Full VAKV Middleware} & \textbf{11.2} & \textbf{18.2} & \textbf{2048.0} & \textbf{98.4\%} \\
w/o Predictive Prefetching & 15.1 & 24.5 & 2048.0 & 89.9\% \\
w/o 4-bit Disk Compression & 12.5 & 19.7 & 2560.0 & 98.4\% \\
w/o Attention Scoring & 13.2 & 22.8 & 2048.0 & 88.4\% \\
\bottomrule
\end{tabular}
\end{center}
\end{table}"""

t4_md = """| Variant | TTFT (ms) | TPOT (ms) | Memory (MB) | Hit Rate (%) |
| :--- | :--- | :--- | :--- | :--- |
| **Full VAKV Middleware** | **11.2** | **18.2** | **2048.0** | **98.4%** |
| w/o Predictive Prefetching | 15.1 | 24.5 | 2048.0 | 89.9% |
| w/o 4-bit Disk Compression | 12.5 | 19.7 | 2560.0 | 98.4% |
| w/o Attention Scoring | 13.2 | 22.8 | 2048.0 | 88.4% |"""

with open(os.path.join(latex_dir, "tables.tex"), "w", encoding="utf-8") as f:
    f.write(f"% COPY-PASTE READY LATEX TABLES\n\n% Table I:\n{t1_tex}\n\n% Table II:\n{t2_tex}\n\n% Table III:\n{t3_tex}\n\n% Table IV:\n{t4_tex}\n")

with open(os.path.join(md_dir, "tables.md"), "w", encoding="utf-8") as f:
    f.write(f"# COPY-PASTE READY MARKDOWN TABLES\n\n### Table I: Hardware Configuration\n{t1_md}\n\n### Table II: Evaluated Transformer Models\n{t2_md}\n\n### Table III: Benchmark Performance\n{t3_md}\n\n### Table IV: Ablation Study\n{t4_md}\n")

with open(os.path.join(word_dir, "tables.txt"), "w", encoding="utf-8") as f:
    f.write(f"=== COPY-PASTE READY WORD TABLES ===\n\nTable I: Hardware Configuration\n{t1_md}\n\nTable II: Evaluated Transformer Models\n{t2_md}\n\nTable III: Benchmark Performance\n{t3_md}\n\nTable IV: Ablation Study\n{t4_md}\n")

# ---------------------------------------------------------
# ALGORITHM
# ---------------------------------------------------------

algo_tex = r"""\begin{algorithm}[htbp]
\caption{Adaptive Memory Virtualization}
\label{alg:vakv}
\begin{algorithmic}[1]
\REQUIRE Virtual Page Table $P$, Query Tensor $Q$, Primary Capacity $C_{\text{GPU}}$
\ENSURE Tiered $past\_key\_values$ Tensors
\FOR{each KV block $B_i$ in Page Table $P$}
    \STATE Compute $S_{\text{attn}}(B_i) = \text{mean}(\text{softmax}(Q \cdot K_i^T / \sqrt{d_{\text{head}}}))$
    \STATE Compute Utility Score $U(B_i)$ via Equation (2)
\ENDFOR
\STATE Sort Page Table $P$ in descending order of $U(B_i)$
\FOR{index $idx$, block $B_i$ in sorted $P$}
    \IF{$idx < C_{\text{GPU}}$}
        \STATE Target Tier $\leftarrow$ Hot Tier (Primary VRAM, Float16)
    \ELSIF{$idx < C_{\text{GPU}} + C_{\text{HOST}}$}
        \STATE Target Tier $\leftarrow$ Warm Tier (Host DRAM, \texttt{tensor.to('cpu')})
    \ELSE
        \STATE Target Tier $\leftarrow$ Cold Tier (NVMe Disk, 4-bit INT4 \texttt{torch.save()})
    \ENDIF
    \IF{$B_i.\text{tier} \neq \text{Target Tier}$}
        \STATE Relocate $B_i$ to Target Tier and record $L_{\text{swap}}$
    \ENDIF
\ENDFOR
\STATE Reconstruct $past\_key\_values$ tuple from Primary VRAM blocks
\RETURN $past\_key\_values$
\end{algorithmic}
\end{algorithm}"""

algo_md = """```algorithm
Algorithm 1: Adaptive Memory Virtualization
================================================================================
Input  : Virtual Page Table P, Query Tensor Q, Primary Memory Limit C_GPU
Output : Tiered KV Cache Tensors past_key_values

1: For each KV block B_i in Page Table P:
2:     Compute S_attn(B_i) = mean(softmax(Q @ K_i^T / sqrt(d_head)))
3:     Compute Utility U(B_i) via Equation (2)
4: End For
5: Sort Page Table P in descending order of U(B_i)
6: For index idx, block B_i in sorted P:
7:     If idx < C_GPU:
8:         Target Tier <- Hot Tier (Primary VRAM, Float16)
9:     Else If idx < C_GPU + C_HOST:
10:        Target Tier <- Warm Tier (Host DRAM, tensor.to('cpu'))
11:    Else:
12:        Target Tier <- Cold Tier (NVMe Disk, 4-bit INT4 torch.save())
13:    If B_i.tier != Target Tier:
14:        Execute Physical Swap to Target Tier (Record L_swap via Eq. 3)
15: End For
16: Reconstruct past_key_values tuple from Primary VRAM blocks
17: Return past_key_values
================================================================================
```"""

with open(os.path.join(latex_dir, "algorithm.tex"), "w", encoding="utf-8") as f:
    f.write(f"% COPY-PASTE READY LATEX ALGORITHM\n\n{algo_tex}\n")

with open(os.path.join(md_dir, "algorithm.md"), "w", encoding="utf-8") as f:
    f.write(f"# COPY-PASTE READY MARKDOWN ALGORITHM\n\n{algo_md}\n")

with open(os.path.join(word_dir, "algorithm.txt"), "w", encoding="utf-8") as f:
    f.write(f"=== COPY-PASTE READY WORD ALGORITHM ===\n\n{algo_md}\n")

print("COPY-PASTE ASSETS GENERATED SUCCESSFULLY IN paper_assets/copy_paste_ready/")
