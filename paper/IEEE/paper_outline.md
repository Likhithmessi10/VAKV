# IEEE Research Paper Outline & Asset Mapping

## Paper Title:
VAKV: Real Hardware PyTorch Adaptive Memory Virtualization Middleware for Long-Horizon LLM Serving

## Structural Mapping:
- **Section I: Introduction** ──► Equations: (1) Linear KV Cache Scaling $M_{\text{KV}}$
- **Section II: Related Work** ──► Citations: PagedAttention, FlexGen, H2O
- **Section III: Methodology** ──► Equations: (2) Attention Utility $U(B_i)$, (3) Swap Latency $L_{\text{swap}}$, (4) Cache Hit Ratio
- **Section IV: System Architecture** ──► Asset: `paper_assets/figures/figure1_system_architecture.png`
- **Section V: VAKV Algorithm** ──► Asset: `paper_assets/algorithms/algorithm1_vakv.txt`
- **Section VI: Experimental Setup** ──► Tables: Table I (Hardware), Table II (Models)
- **Section VII: Results** ──► Assets: `figure2_gpu_memory.png`, `figure3_ttft_comparison.png`, `figure4_latency_comparison.png`, `figure5_memory_tier_distribution.png`, Table III (Benchmarks), Table IV (Ablations)
- **Section VIII: Discussion & Limitations**
- **Section IX: Conclusion**

## Asset File Paths:
- Figures: `paper_assets/figures/figure1_system_architecture.png` ... `figure5_memory_tier_distribution.png`
- Tables: `paper_assets/tables/table1_hardware.txt` ... `table4_ablation.txt`
- Equations: `paper_assets/equations/equation1_mkv.txt` ... `equation4_hit_ratio.txt`
- Algorithm: `paper_assets/algorithms/algorithm1_vakv.txt`
