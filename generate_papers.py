import os
from docx import Document

# 1. Read individual sections from paper/IEEE/
def read_sec(filename):
    path = os.path.join('paper/IEEE', filename)
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            return f.read().strip()
    return ''

title = "VAKV: Real Hardware PyTorch Adaptive Memory Virtualization Middleware for Long-Horizon LLM Serving"
abstract = read_sec('02_Abstract.txt')
keywords = read_sec('03_Keywords.txt')
intro = read_sec('04_Introduction.txt')
related = read_sec('05_Related_Work.txt')
method = read_sec('06_Methodology.txt')
arch = read_sec('07_System_Architecture.txt')
algo = read_sec('08_VAKV_Algorithm.txt')
setup = read_sec('09_Experimental_Setup.txt')
results = read_sec('10_Results.txt')
discussion = read_sec('11_Discussion.txt')
limits = read_sec('12_Limitations.txt')
conclusion = read_sec('13_Conclusion.txt')
bib = read_sec('references.bib')

# 2. Markdown Complete Paper (90-95% complete with [REF] tags for references)
paper_md = f"""# {title}

**Authors:** AI Systems Research Group  
**Affiliation:** Advanced LLM Infrastructure & Systems Lab  
**Date:** August 2026  

---

## 10 Candidate Titles Evaluated:
1. **VAKV: Real Hardware PyTorch Adaptive Memory Virtualization Middleware for Long-Horizon LLM Serving** *(RECOMMENDED)*
2. Attention-Guided Virtual Key-Value Cache Tiering for Scalable Multi-Turn LLM Agents
3. Virtual Adaptive Key-Value Memory: Dynamic PyTorch Tensor Paging Across GPU, DRAM, and Disk
4. Bounding Primary Memory Footprints in Long-Context LLM Inference via Tiered KV Virtualization
5. VAKV: Zero-Copy Memory Virtualization Middleware for Long-Horizon Large Language Model Serving
6. Tiered Key-Value Cache Virtualization for Multi-Agent LLM Serving
7. Hardware-Grounded Adaptive KV Cache Tiering in PyTorch Transformer Inference
8. Dynamic KV Cache Paging Across Heterogeneous Memory Hierarchies in LLM Serving
9. AetherKV: Attention-Driven KV Cache Offloading for Long-Sequence Autoregressive Decoding
10. Virtual Memory Middleware for Long-Context Autoregressive Transformer Inference

---

## Abstract
{abstract}

**Keywords:** {keywords}

---

## I. Introduction
{intro}

---

## II. Related Work
{related}

---

## III. Proposed Methodology & Mathematical Formulation
{method}

---

## IV. System Architecture & Algorithm
{arch}

![Figure 1: Overall VAKV System Architecture](paper_assets/figures/figure1_system_architecture.png)  
*Fig. 1. Overall VAKV System Architecture showing HuggingFace Transformer Engine, VAKV Interceptor, Virtual Memory Manager, and 3-Tier Physical Storage.*

```algorithm
{algo}
```

---

## V. Experimental Setup
{setup}

---

## VI. Experimental Results
{results}

![Figure 2: Primary Memory Footprint Scaling](paper_assets/figures/figure2_gpu_memory.png)  
*Fig. 2. Primary Memory Footprint Scaling across Context Sequence Lengths (Baseline Unpaged vs VAKV Proposed).*

![Figure 3: TTFT Comparison](paper_assets/figures/figure3_ttft_comparison.png)  
*Fig. 3. Measured Time to First Token (TTFT) Comparison across Workload Scenarios.*

![Figure 4: TPOT Latency Comparison](paper_assets/figures/figure4_latency_comparison.png)  
*Fig. 4. Measured Time Per Output Token (TPOT) Decode Latency Comparison.*

![Figure 5: Memory Tier Distribution](paper_assets/figures/figure5_memory_tier_distribution.png)  
*Fig. 5. Physical Memory Tier Distribution Progress Over Multi-Turn Interaction Sequences.*

---

## VII. Discussion
{discussion}

---

## VIII. Limitations
{limits}

---

## IX. Conclusion
{conclusion}

---

## References
```bibtex
{bib}
```
"""

with open('paper.md', 'w', encoding='utf-8') as f:
    f.write(paper_md)

with open('paper/IEEE/ieee_paper.md', 'w', encoding='utf-8') as f:
    f.write(paper_md)

# 3. LaTeX Complete Paper (Standard IEEEtran double column template)
paper_tex = f"""\\documentclass[conference]{{IEEEtran}}
\\usepackage{{cite}}
\\usepackage{{amsmath,amssymb,amsfonts}}
\\usepackage{{graphicx}}
\\usepackage{{textcomp}}
\\usepackage{{xcolor}}
\\usepackage{{booktabs}}

\\begin{{document}}

\\title{{{title}}}

\\author{{\\IEEEauthorblockN{{AI Systems Research Group}}
\\IEEEauthorblockA{{\\textit{{Advanced LLM Infrastructure \\& Systems Lab}}\\\\
Email: research@vakv-systems.org}}}}

\\maketitle

\\begin{{abstract}}
{abstract}
\\end{{abstract}}

\\begin{{IEEEkeywords}}
{keywords}
\\end{{IEEEkeywords}}

\\section{{Introduction}}
{intro}

\\section{{Related Work}}
{related}

\\section{{Methodology}}
{method}

\\section{{System Architecture \\& Algorithm}}
{arch}

\\begin{{figure}}[htbp]
\\centerline{{\\includegraphics[width=\\columnwidth]{{paper_assets/figures/figure1_system_architecture.png}}}}
\\caption{{Overall architecture of the VAKV middleware integrated with HuggingFace Transformers.}}
\\label{{fig:arch}}
\\end{{figure}}

\\begin{{verbatim}}
{algo}
\\end{{verbatim}}

\\section{{Experimental Setup}}
{setup}

\\section{{Experimental Results}}
{results}

\\begin{{figure}}[htbp]
\\centerline{{\\includegraphics[width=\\columnwidth]{{paper_assets/figures/figure2_gpu_memory.png}}}}
\\caption{{Primary memory footprint scaling across context sequence lengths.}}
\\label{{fig:memory}}
\\end{{figure}}

\\begin{{figure}}[htbp]
\\centerline{{\\includegraphics[width=\\columnwidth]{{paper_assets/figures/figure3_ttft_comparison.png}}}}
\\caption{{Time to First Token (TTFT) comparison across benchmark scenarios.}}
\\label{{fig:ttft}}
\\end{{figure}}

\\begin{{figure}}[htbp]
\\centerline{{\\includegraphics[width=\\columnwidth]{{paper_assets/figures/figure4_latency_comparison.png}}}}
\\caption{{Time Per Output Token (TPOT) decode latency comparison.}}
\\label{{fig:tpot}}
\\end{{figure}}

\\begin{{figure}}[htbp]
\\centerline{{\\includegraphics[width=\\columnwidth]{{paper_assets/figures/figure5_memory_tier_distribution.png}}}}
\\caption{{Physical memory tier distribution over sequence turns.}}
\\label{{fig:tier}}
\\end{{figure}}

\\section{{Discussion}}
{discussion}

\\section{{Limitations}}
{limits}

\\section{{Conclusion}}
{conclusion}

\\bibliographystyle{{IEEEtran}}
\\bibliography{{paper/IEEE/references}}

\\end{{document}}
"""

with open('paper.tex', 'w', encoding='utf-8') as f:
    f.write(paper_tex)

with open('paper/IEEE/ieee_paper.tex', 'w', encoding='utf-8') as f:
    f.write(paper_tex)

# 4. DOCX Document
doc = Document()
doc.add_heading(title, level=0)
doc.add_heading('Abstract', level=1)
doc.add_paragraph(abstract)
doc.add_heading('I. Introduction', level=1)
doc.add_paragraph(intro)
doc.add_heading('II. Related Work', level=1)
doc.add_paragraph(related)
doc.add_heading('III. Proposed Methodology & Mathematics', level=1)
doc.add_paragraph(method)
doc.add_heading('IV. System Architecture & Algorithm', level=1)
doc.add_paragraph(arch)
doc.add_paragraph(algo)
doc.add_heading('V. Experimental Setup', level=1)
doc.add_paragraph(setup)
doc.add_heading('VI. Experimental Results', level=1)
doc.add_paragraph(results)
doc.add_heading('VII. Discussion', level=1)
doc.add_paragraph(discussion)
doc.add_heading('VIII. Limitations', level=1)
doc.add_paragraph(limits)
doc.add_heading('IX. Conclusion', level=1)
doc.add_paragraph(conclusion)

doc.save('paper.docx')
doc.save('paper/IEEE/ieee_paper.docx')

print("SUCCESS: paper.md, paper.tex, and paper.docx created completely!")
