"""Minimal IEEE-conference-style DOCX writer (python-docx) with native Word equations."""
from __future__ import annotations

import copy
import os
import re

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Inches, Cm
from lxml import etree

MML2OMML = r"C:\Program Files\Microsoft Office\root\Office16\MML2OMML.XSL"
_xslt = etree.XSLT(etree.parse(MML2OMML)) if os.path.exists(MML2OMML) else None


def _set_cols(section, n, space_cm=0.42):
    sectPr = section._sectPr
    cols = sectPr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        sectPr.append(cols)
    cols.set(qn("w:num"), str(n))
    cols.set(qn("w:space"), str(int(space_cm * 567)))


class IEEEDoc:
    def __init__(self):
        self.d = Document()
        s = self.d.sections[0]
        s.page_width, s.page_height = Inches(8.5), Inches(11)
        s.top_margin, s.bottom_margin = Inches(0.75), Inches(1.0)
        s.left_margin = s.right_margin = Inches(0.625)
        st = self.d.styles["Normal"]
        st.font.name = "Times New Roman"
        st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        st.font.size = Pt(10)
        pf = st.paragraph_format
        pf.space_after = Pt(0)
        pf.space_before = Pt(0)
        pf.line_spacing = 1.0
        self.sec_no = 0
        self.sub_no = 0
        self.fig_no = 0
        self.tab_no = 0
        self.eq_no = 0

    # ------------------------------------------------------------------ header
    def title(self, text, authors: list[dict]):
        p = self.d.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(text)
        r.font.size = Pt(22)
        p.paragraph_format.space_after = Pt(12)
        # IEEE author grid: rows of up to three borderless blocks
        for start in range(0, len(authors), 3):
            row = authors[start:start + 3]
            t = self.d.add_table(rows=1, cols=len(row))
            t.alignment = WD_TABLE_ALIGNMENT.CENTER
            for cell, a in zip(t.rows[0].cells, row):
                cell.width = Inches(7.25 / 3)
                lines = [(a["name"], dict(bold=True, size=11)), (a["role"], dict(italic=True, size=9)),
                         (a["inst"], dict(italic=True, size=9)), (a["place"], dict(size=9)), (a["email"], dict(size=9))]
                cp = cell.paragraphs[0]
                for k, (txt, fmt) in enumerate(lines):
                    if k:
                        cp = cell.add_paragraph()
                    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    run = cp.add_run(txt)
                    run.font.size = Pt(fmt["size"])
                    run.bold = fmt.get("bold", False)
                    run.italic = fmt.get("italic", False)
            sp = self.d.add_paragraph()
            sp.paragraph_format.space_after = Pt(4)
        new = self.d.add_section(WD_SECTION.CONTINUOUS)
        _set_cols(new, 2)

    def abstract(self, text, keywords):
        p = self.d.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        r = p.add_run("Abstract\u2014")
        r.bold, r.italic = True, True
        r.font.size = Pt(9)
        r = p.add_run(text)
        r.bold = True
        r.font.size = Pt(9)
        p = self.d.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(6)
        r = p.add_run("Index Terms\u2014")
        r.bold, r.italic = True, True
        r.font.size = Pt(9)
        r = p.add_run(keywords)
        r.bold = True
        r.font.size = Pt(9)

    # ---------------------------------------------------------------- headings
    def section(self, text):
        self.sec_no += 1
        self.sub_no = 0
        roman = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"][self.sec_no - 1]
        p = self.d.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(f"{roman}. {text.upper()}")
        r.font.size = Pt(10)
        r.font.small_caps = True

    def subsection(self, text):
        self.sub_no += 1
        p = self.d.add_paragraph()
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(f"{chr(64 + self.sub_no)}. {text}")
        r.italic = True

    # ------------------------------------------------------------------- body
    def para(self, text, indent=True, size=10, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
        """Text with lightweight markup: **bold**, *italic*, `code`."""
        p = self.d.add_paragraph()
        p.alignment = align
        if indent:
            p.paragraph_format.first_line_indent = Cm(0.35)
        for tok in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", text):
            if not tok:
                continue
            if tok.startswith("**"):
                r = p.add_run(tok[2:-2]); r.bold = True
            elif tok.startswith("*"):
                r = p.add_run(tok[1:-1]); r.italic = True
            elif tok.startswith("`"):
                r = p.add_run(tok[1:-1]); r.font.name = "Courier New"; r.font.size = Pt(size - 1)
                continue
            else:
                r = p.add_run(tok)
            r.font.size = Pt(size)
        return p

    def bullets(self, items):
        for it in items:
            p = self.para("\u2022 " + it, indent=False)
            p.paragraph_format.left_indent = Cm(0.35)
            p.paragraph_format.first_line_indent = Cm(-0.25)

    def equation(self, mathml: str):
        self.eq_no += 1
        tbl = self.d.add_table(rows=1, cols=2)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = False
        c0, c1 = tbl.rows[0].cells
        c0.width, c1.width = Inches(2.95), Inches(0.4)
        p = c0.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        mml = f'<math xmlns="http://www.w3.org/1998/Math/MathML">{mathml}</math>'
        omml = _xslt(etree.fromstring(mml)).getroot()
        p._p.append(copy.deepcopy(omml))
        q = c1.paragraphs[0]
        q.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        q.add_run(f"({self.eq_no})")
        return self.eq_no

    def figure(self, path, caption, width_in=3.4, wide=False):
        self.fig_no += 1
        if wide:
            self._span(True)
        p = self.d.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(path, width=Inches(7.0 if wide else width_in))
        c = self.para(f"Fig. {self.fig_no}. {caption}", indent=False, size=8)
        c.paragraph_format.space_after = Pt(6)
        if wide:
            self._span(False)
        return self.fig_no

    def table(self, caption, header, rows, col_widths=None, wide=False, size=7.5):
        self.tab_no += 1
        roman = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"][self.tab_no - 1]
        if wide:
            self._span(True)
        p = self.d.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(f"TABLE {roman}\n{caption.upper()}")
        r.font.size = Pt(8)
        r.font.small_caps = True
        t = self.d.add_table(rows=1 + len(rows), cols=len(header))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, row in enumerate([header] + rows):
            for j, val in enumerate(row):
                cell = t.rows[i].cells[j]
                cell.text = ""
                cp = cell.paragraphs[0]
                cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
                run = cp.add_run(str(val))
                run.font.size = Pt(size)
                run.bold = i == 0
                if col_widths:
                    cell.width = Inches(col_widths[j])
        self.d.add_paragraph().paragraph_format.space_after = Pt(2)
        if wide:
            self._span(False)
        return self.tab_no

    def algorithm(self, title, lines):
        p = self.d.add_paragraph()
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(title)
        r.bold = True
        r.font.size = Pt(8.5)
        for i, l in enumerate(lines, 1):
            q = self.d.add_paragraph()
            q.paragraph_format.keep_with_next = i < len(lines)
            indent = len(l) - len(l.lstrip(" "))
            q.paragraph_format.left_indent = Cm(0.25 * indent / 2)
            rr = q.add_run(f"{i:>2}: ")
            rr.font.size = Pt(8)
            self._rich(q, l.strip(), 8)
        self.d.paragraphs[-1].paragraph_format.space_after = Pt(6)

    def _rich(self, p, text, size):
        for tok in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text):
            if not tok:
                continue
            if tok.startswith("**"):
                r = p.add_run(tok[2:-2]); r.bold = True
            elif tok.startswith("*"):
                r = p.add_run(tok[1:-1]); r.italic = True
            else:
                r = p.add_run(tok)
            r.font.size = Pt(size)

    def references(self, refs):
        self.section("References") if False else None
        p = self.d.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(8)
        r = p.add_run("REFERENCES")
        r.font.size = Pt(10)
        r.font.small_caps = True
        for i, ref in enumerate(refs, 1):
            q = self.d.add_paragraph()
            q.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            q.paragraph_format.left_indent = Cm(0.6)
            q.paragraph_format.first_line_indent = Cm(-0.6)
            self._rich(q, f"[{i}]\t{ref}", 8)

    def _span(self, start):
        """Switch to a one-column section for a page-wide float, then back to two columns."""
        new = self.d.add_section(WD_SECTION.CONTINUOUS)
        _set_cols(new, 1 if start else 2)

    def save(self, path):
        self.d.save(path)
