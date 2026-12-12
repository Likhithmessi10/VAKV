"""Build the review-submission documents: abstract DOCX and a plain project PPT.

All numbers come from research/paper/build_paper.results_data(), which reads the measured logs.
Run:  python research/submission/make_submission.py
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.join(HERE, "..", "paper")
sys.path.insert(0, PAPER)
import build_paper as bp  # noqa: E402

from docx import Document  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: E402
from docx.shared import Pt  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE  # noqa: E402
from pptx.enum.text import PP_ALIGN  # noqa: E402
from pptx.util import Inches, Pt as PPt  # noqa: E402

R = bp.results_data()
STUDENTS = [a for a in bp.AUTHORS if "Professor" not in a["role"]]
GUIDE = [a for a in bp.AUTHORS if "Professor" in a["role"]]
DEPT = "Department of CSE (AI&ML), " + bp.INST + ", Agiripalli, A.P, India"


# ----------------------------------------------------------------------------- references (IEEE style)
def bib_entries():
    text = open(os.path.join(PAPER, "references.bib"), encoding="utf-8").read()
    out = {}
    for m in re.finditer(r"@\w+\{(\w+),(.*?)\n\}", text, re.S):
        fields = dict((k.lower(), v) for k, v in re.findall(r"(\w+)\s*=\s*\{(.*)\},?\s*$", m.group(2), re.M))
        out[m.group(1)] = fields
    return out


def clean(s):
    s = re.sub(r"\\'\{?(\w)\}?", r"\1", s)
    s = re.sub(r"\$_(\w+)\$", r"\1", s.replace("$_{", "$_").replace("}$", "$"))
    return s.replace("{", "").replace("}", "").replace("\\&", "&")


def ieee_ref(f):
    authors = [a.strip() for a in clean(f["author"]).split(" and ")]
    names = []
    for a in authors:
        if a == "others":
            names.append("et al.")
            continue
        last, _, first = a.partition(",")
        initials = " ".join(p[0] + "." for p in first.replace("-", " ").split())
        names.append(f"{initials} {last.strip()}".strip())
    if len(names) > 3:
        names = names[:1] + ["et al."]
    who = ", ".join(n for n in names if n != "et al.") + (" et al." if "et al." in names else "")
    venue = clean(f.get("booktitle") or f.get("journal", ""))
    return f'{who}, "{clean(f["title"])}," {venue}, {f["year"]}.'


REF_KEYS = ["tang2024quest", "lee2024infinigen", "sheng2023flexgen", "kwon2023pagedattention",
            "zhang2023h2o", "xiao2024streamingllm", "liu2024kivi", "qwen2025qwen25"]


# ----------------------------------------------------------------------------- abstract DOCX
def build_docx(path):
    d = Document()
    st = d.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(12)
    for sec in d.sections:
        sec.top_margin = sec.bottom_margin = Pt(54)
        sec.left_margin = sec.right_margin = Pt(64)

    def para(text, size=12, bold=False, italic=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=6):
        p = d.add_paragraph()
        p.alignment = align
        p.paragraph_format.space_after = Pt(after)
        r = p.add_run(text)
        r.font.size, r.bold, r.italic = Pt(size), bold, italic
        return p

    para(bp.TITLE, 15, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=8)
    for a in bp.AUTHORS:
        para(a["name"], 11, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=0)
        para(f'{a["role"]}, {a["inst"]}, {a["place"]}', 9, align=WD_ALIGN_PARAGRAPH.CENTER, after=0)
        para(a["email"], 9, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=4)

    para("Abstract", 12, bold=True, align=WD_ALIGN_PARAGRAPH.LEFT, after=2)
    para(bp.abstract_text(R), 11, after=6)
    p = para("", 11, align=WD_ALIGN_PARAGRAPH.LEFT)
    p.add_run("Keywords: ").bold = True
    p.add_run(bp.KEYWORDS + ".").italic = True
    d.save(path)


# ----------------------------------------------------------------------------- PPT
BLACK = RGBColor(0, 0, 0)
GREY = RGBColor(0x40, 0x40, 0x40)


def build_pptx(path):
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    blank = prs.slide_layouts[6]
    W = prs.slide_width

    def textbox(slide, x, y, w, h, lines, size=20, bold=False, align=PP_ALIGN.LEFT, bullets=False):
        tb = slide.shapes.add_textbox(x, y, w, h)
        tf = tb.text_frame
        tf.word_wrap = True
        for i, line in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            p.space_after = PPt(8)
            r = p.add_run()
            r.text = ("\u2022  " + line) if bullets and line else line
            r.font.size, r.font.bold, r.font.color.rgb = PPt(size), bold, BLACK
            r.font.name = "Calibri"
        return tb

    def slide(title, lines=None, size=20, bullets=True):
        s = prs.slides.add_slide(blank)
        textbox(s, Inches(0.6), Inches(0.35), W - Inches(1.2), Inches(0.9), [title], 32, bold=True)
        ln = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(0.6), Inches(1.25), W - Inches(0.6), Inches(1.25))
        ln.line.color.rgb, ln.line.width = BLACK, PPt(1.5)
        if lines:
            textbox(s, Inches(0.7), Inches(1.5), W - Inches(1.4), Inches(5.6), lines, size, bullets=bullets)
        return s

    big_k = R["big"] // 1000

    # 1. Title
    s = prs.slides.add_slide(blank)
    textbox(s, Inches(0.8), Inches(2.0), W - Inches(1.6), Inches(2.2), [bp.TITLE], 36, bold=True, align=PP_ALIGN.CENTER)
    textbox(s, Inches(0.8), Inches(4.6), W - Inches(1.6), Inches(1.2),
            ["Department of CSE (AI&ML)", bp.INST, "Agiripalli, A.P, India"], 18, align=PP_ALIGN.CENTER)

    # 2. Team
    s = slide("Team Details")
    tbl = s.shapes.add_table(len(STUDENTS) + 1, 3, Inches(1.5), Inches(1.6), W - Inches(3.0), Inches(3.4)).table
    for j, h in enumerate(["S.No", "Name", "Roll Number"]):
        tbl.cell(0, j).text = h
    for i, a in enumerate(STUDENTS, 1):
        tbl.cell(i, 0).text, tbl.cell(i, 1).text, tbl.cell(i, 2).text = str(i), a["name"], ""
    tbl.columns[0].width, tbl.columns[1].width = Inches(1.2), Inches(6.0)
    tbl.columns[2].width = W - Inches(3.0) - Inches(7.2)
    for row in tbl.rows:
        for c in row.cells:
            c.fill.background()
            for p in c.text_frame.paragraphs:
                for r in p.runs:
                    r.font.size, r.font.color.rgb = PPt(20), BLACK
    for c in tbl.rows[0].cells:
        for r in c.text_frame.paragraphs[0].runs:
            r.font.bold = True
    if GUIDE:
        g = GUIDE[0]
        textbox(s, Inches(1.5), Inches(5.4), W - Inches(3.0), Inches(1.0),
                [f'Project Guide: {g["name"]}, {g["role"].split(",")[0]}', "Department of CSE (AI&ML)"], 20)

    # 3. Abstract (slide-length version of the paper abstract; same measured numbers)
    slide("Abstract", [
        "The KV cache of a large language model grows with every token and, on small consumer GPUs, "
        "limits how long a context the model can handle.",
        "VAKV is a drop-in KV cache for Hugging Face Transformers that splits the cache into 64-token "
        "blocks stored in three tiers: GPU memory, CPU RAM, and a 4-bit compressed file on SSD.",
        "Lossless mode gives output bit-for-bit identical to the standard cache; sparse mode attends to "
        "only the 2,048 most useful tokens, chosen by a query-aware utility score.",
        f"On a 4 GB RTX 3050 with Qwen2.5-1.5B at {big_k}K tokens, sparse mode decodes at "
        f"{R['s_tpot_big']:.0f} ms/token versus {R['full_tpot_big'] / 1000:.1f} s/token for the full cache, "
        "with the same retrieval accuracy up to 16K tokens.",
    ], 20)

    # 4. Problem statement
    slide("Problem Statement", [
        "LLMs store a key-value (KV) cache for every past token; its size grows linearly with context length.",
        f"On a 4 GB laptop GPU, Qwen2.5-1.5B's cache no longer fits at long contexts: at {big_k}K tokens "
        f"peak memory reaches {R['full_peak_big']:,.0f} MB.",
        "The driver then spills memory to system RAM and generation slows to "
        f"{R['full_tpot_big'] / 1000:.1f} seconds per token.",
        "Existing fixes either delete old tokens (losing information) or move whole layers to the CPU (slow).",
        "Need: run long contexts on a small GPU, fast, without permanently discarding any token.",
    ])

    # 5. Objectives
    slide("Objectives", [
        "Design a three-tier KV cache (GPU / CPU RAM / SSD) that keeps GPU memory within a small budget.",
        "Provide a lossless mode whose output is exactly identical to the standard cache.",
        "Provide a sparse mode that selects the most useful blocks per step using a utility score.",
        "Compress cold blocks to 4 bits to reduce RAM and disk use.",
        "Integrate as a drop-in cache for Hugging Face Transformers (no model changes).",
        "Measure memory, latency and accuracy honestly against standard baselines on real hardware.",
    ])

    # 6. Existing system
    slide("Existing System", [
        "Full GPU cache (Hugging Face DynamicCache): fastest when it fits, fails or slows sharply when it does not.",
        "Layer offloading (Hugging Face, FlexGen): moves whole layers to CPU; transfers dominate run time.",
        "Token eviction (H2O, StreamingLLM, SnapKV): deletes tokens permanently; later questions can lose facts.",
        "Quest (base paper, ICML 2024): query-aware page selection, but the whole cache stays on the GPU.",
        "InfiniGen (OSDI 2024): CPU-resident cache with prefetching, aimed at larger server GPUs.",
        "Gap: little work targets a single long request on a 4 GB consumer GPU without losing tokens.",
    ])

    # 7. Proposed system
    slide("Proposed System / Methodology", [
        "Split each layer's KV cache into 64-token blocks with write-once backing copies (nothing is deleted).",
        "Hot tier: GPU fp16 blocks.  Warm tier: pinned CPU RAM.  Cold tier: INT4 (group 32) file on NVMe SSD.",
        "Lossless mode: fetch every block just in time, layer by layer, in order - output is bit-exact.",
        "Sparse mode: score blocks with utility U = 0.45 attention bound + 0.35 recency + 0.10 frequency + 0.10 sink-prefix.",
        "Always keep the first (sink) block and the 4 most recent blocks; fill the rest of a 2,048-token budget by score.",
        "Implemented in PyTorch on the Transformers Cache API; evaluated on Qwen2.5-0.5B and 1.5B.",
    ], 19)

    # 8. Block diagram (native shapes, no images)
    s = slide("Block Diagram / System Architecture")

    def box(x, y, w, h, text, size=16, bold=False):
        sh = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        sh.fill.background()
        sh.line.color.rgb, sh.line.width = BLACK, PPt(1.5)
        tf = sh.text_frame
        tf.word_wrap = True
        for i, line in enumerate(text.split("\n")):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = PP_ALIGN.CENTER
            r = p.add_run()
            r.text = line
            r.font.size, r.font.bold, r.font.color.rgb = PPt(size), bold and i == 0, BLACK
        return sh

    def arrow(x1, y1, x2, y2):
        c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
        c.line.color.rgb, c.line.width = BLACK, PPt(1.5)
        c.line._get_or_add_ln().append(
            c.line._get_or_add_ln().makeelement(
                "{http://schemas.openxmlformats.org/drawingml/2006/main}tailEnd", {"type": "triangle"}))

    box(0.5, 1.7, 2.3, 1.0, "Input Prompt\n(long context)", bold=True)
    box(3.4, 1.7, 2.8, 1.0, "LLM (Qwen2.5)\nHugging Face Transformers", bold=True)
    box(6.8, 1.5, 3.0, 1.4, "VAKV Cache Manager\nsplit into 64-token blocks\nwrite-once backing copies", 15, bold=True)
    box(10.4, 1.5, 2.5, 1.4, "Block Selector\nlossless: all blocks\nsparse: utility top-k", 15, bold=True)
    box(3.4, 4.6, 2.8, 1.3, "Hot Tier\nGPU memory (fp16)", bold=True)
    box(6.8, 4.6, 3.0, 1.3, "Warm Tier\npinned CPU RAM (fp16)", bold=True)
    box(10.4, 4.6, 2.5, 1.3, "Cold Tier\nNVMe SSD (INT4)", bold=True)
    box(0.5, 4.6, 2.3, 1.3, "Output Tokens", bold=True)
    arrow(2.8, 2.2, 3.4, 2.2)
    arrow(6.2, 2.2, 6.8, 2.2)
    arrow(9.8, 2.2, 10.4, 2.2)
    arrow(8.3, 2.9, 8.3, 4.6)
    arrow(7.4, 2.9, 4.8, 4.6)
    arrow(9.2, 2.9, 11.6, 4.6)
    arrow(4.8, 2.7, 4.8, 4.6)
    arrow(3.4, 5.25, 2.8, 5.25)
    textbox(s, Inches(3.4), Inches(6.1), Inches(9.5), Inches(0.6),
            ["Selected blocks are gathered into GPU memory just in time for each layer's attention."], 14)

    # 9. Results
    s = slide("Expected Outcomes / Results")
    rows = [("Method", "Time per token", "Peak GPU memory"),
            ("Full GPU cache", f"{R['full_tpot_big']:,.0f} ms", f"{R['full_peak_big']:,.0f} MB"),
            ("HF layer offload", f"{R['o_tpot_big']:,.0f} ms", f"{R['o_peak_big']:,.0f} MB"),
            ("VAKV lossless", f"{R['l_tpot_big']:,.0f} ms", f"{R['l_peak_big']:,.0f} MB"),
            ("VAKV sparse", f"{R['s_tpot_big']:,.0f} ms", f"{R['s_peak_big']:,.0f} MB")]
    tbl = s.shapes.add_table(len(rows), 3, Inches(0.8), Inches(1.5), Inches(7.2), Inches(2.6)).table
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            c = tbl.cell(i, j)
            c.text = v
            c.fill.background()
            for r in c.text_frame.paragraphs[0].runs:
                r.font.size, r.font.color.rgb, r.font.bold = PPt(16), BLACK, i == 0 or i == len(rows) - 1
    textbox(s, Inches(0.8), Inches(4.15), Inches(7.2), Inches(0.5),
            [f"Qwen2.5-1.5B, {R['big']:,} tokens, RTX 3050 Laptop GPU (4 GB)"], 13)
    textbox(s, Inches(8.4), Inches(1.5), Inches(4.5), Inches(5.6), [
        f"Sparse mode ~{R['full_tpot_big'] / R['s_tpot_big']:.0f}x faster than the full cache at {big_k}K tokens.",
        "Lossless mode is bit-exact and faster than HF offload from 16K tokens up.",
        "Retrieval accuracy: sparse mode 100%, same as full cache (up to 16K); recency/window baselines 20-60%.",
        f"Limitation: slower than the full cache at 4K ({R['s_tpot_small']:.0f} vs {R['full_tpot_small']:.0f} ms).",
    ], 16, bullets=True)

    # 10. References
    bib = bib_entries()
    refs = [f"[{i}] {ieee_ref(bib[k])}" for i, k in enumerate(REF_KEYS, 1)]
    slide("References", refs, 14, bullets=False)

    prs.save(path)


if __name__ == "__main__":
    build_docx(os.path.join(HERE, "VAKV_Abstract.docx"))
    build_pptx(os.path.join(HERE, "VAKV_Presentation.pptx"))
    print("built")
