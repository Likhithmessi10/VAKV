"""IEEEtran LaTeX writer with the same interface as docx_ieee.IEEEDoc."""
from __future__ import annotations

import os
import re

UNI = {
    "â_i": r"$\hat{a}_i$", "â": r"$\hat{a}$", "Δt_i": r"$\Delta t_i$", "𝒮": r"$\mathcal{S}$", "ℛ_t": r"$\mathcal{R}_t$",
    "β": r"$\beta$", "γ": r"$\gamma$", "ℓ": r"$\ell$", "𝒜": r"$\mathcal{A}$", "←": r"$\leftarrow$", "∪": r"$\cup$",
    "∥": r"$\Vert$", "−": "-", "·": r"$\cdot$", "×": r"$\times$", "≈": r"$\approx$", "≤": r"$\le$", "≥": r"$\ge$",
    "—": "---", "–": "--", "• ": "", "|Δlogit|": r"$|\Delta$logit$|$", "f_i": r"$f_i$", "k^max": r"$k^{max}$",
    "k^min": r"$k^{min}$", "k_t": r"$k_t$", "v_t": r"$v_t$", "q_ℓ": r"$q_\ell$", "a_i": r"$a_i$", "U_i": r"$U_i$",
    "w_a": r"$w_a$", "w_r": r"$w_r$", "w_f": r"$w_f$", "w_p": r"$w_p$", "μ": r"$\mu$", "±": r"$\pm$",
}


def esc(t: str) -> str:
    t = t.replace("\\", r"\textbackslash{}")
    for a, b in [("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\~{}"),
                 ("^", r"\^{}")]:
        t = t.replace(a, b)
    return t


def rich(t: str) -> str:
    out = []
    for tok in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", t):
        if not tok:
            continue
        if tok.startswith("**"):
            out.append(r"\textbf{" + rich_plain(tok[2:-2]) + "}")
        elif tok.startswith("*"):
            out.append(r"\emph{" + rich_plain(tok[1:-1]) + "}")
        elif tok.startswith("`"):
            out.append(r"\texttt{" + esc(tok[1:-1]) + "}")
        else:
            out.append(rich_plain(tok))
    return "".join(out)


def rich_plain(t: str) -> str:
    # protect unicode math tokens, escape the rest
    keys = sorted(UNI, key=len, reverse=True)
    pat = "(" + "|".join(re.escape(k) for k in keys) + ")"
    parts = re.split(pat, t)
    return "".join(UNI[p] if p in UNI else esc(p) for p in parts)


class LatexDoc:
    def __init__(self):
        self.body: list[str] = []
        self.head = ""
        self.fig_no = 0

    def title(self, text, authors):
        blocks = []
        for a in authors:
            blocks.append(r"\IEEEauthorblockN{" + esc(a["name"]) + "}\n"
                          + r"\IEEEauthorblockA{\textit{" + esc(a["role"]) + "}\\\\\\textit{" + esc(a["inst"])
                          + r"}\\" + esc(a["place"]) + r"\\" + esc(a["email"]) + "}")
        self.head = r"\title{" + esc(text) + "}\n" + r"\author{" + "\n\\and\n".join(blocks) + "}\n"

    def abstract(self, text, keywords):
        self.body.append(r"\begin{abstract}" + rich(text) + r"\end{abstract}")
        self.body.append(r"\begin{IEEEkeywords}" + rich(keywords) + r"\end{IEEEkeywords}")

    def section(self, text):
        self.body.append(r"\section{" + esc(text) + "}")

    def subsection(self, text):
        self.body.append(r"\subsection{" + esc(text) + "}")

    def para(self, text, indent=True, **kw):
        self.body.append(("" if indent else r"\noindent ") + rich(text) + "\n")

    def bullets(self, items):
        self.body.append(r"\begin{itemize}" + "".join(r"\item " + rich(i) + "\n" for i in items) + r"\end{itemize}")

    def equation(self, latex):
        self.body.append(r"\begin{equation}" + latex + r"\end{equation}")

    def figure(self, path, caption, width_in=3.4, wide=False):
        env = "figure*" if wide else "figure"
        name = os.path.splitext(os.path.basename(path))[0]
        width = r"\textwidth" if wide else r"\columnwidth"
        cap = rich(caption)
        self.body.append(rf"\begin{{{env}}}[t]\centering\includegraphics[width={width}]"
                         rf"{{figures/{name}.pdf}}\caption{{{cap}}}\end{{{env}}}")

    def table(self, caption, header, rows, col_widths=None, wide=False, size=7.5):
        env = "table*" if wide else "table"
        cols = "l" + "c" * (len(header) - 1)
        lines = [rf"\begin{{{env}}}[t]\centering\caption{{{esc(caption)}}}\scriptsize",
                 r"\begin{tabular}{" + cols + r"}\toprule",
                 " & ".join(r"\textbf{" + rich_plain(str(h)) + "}" for h in header) + r"\\\midrule"]
        for r in rows:
            lines.append(" & ".join(rich_plain(str(c)) for c in r) + r"\\")
        lines.append(r"\bottomrule\end{tabular}" + rf"\end{{{env}}}")
        self.body.append("\n".join(lines))

    def algorithm(self, title, lines):
        out = [r"\begin{figure}[t]\small\hrule\smallskip\noindent\textbf{" + rich_plain(title) + r"}\smallskip\hrule",
               r"\begin{enumerate}\setlength\itemsep{0pt}"]
        for l in lines:
            ind = (len(l) - len(l.lstrip(" "))) // 2
            out.append(r"\item " + r"\hspace*{" + f"{ind}em" + "}" + rich(l.strip()))
        out.append(r"\end{enumerate}\hrule\end{figure}")
        self.body.append("\n".join(out))

    def references(self, refs):
        self.body.append(r"\begin{thebibliography}{99}" + "".join(
            rf"\bibitem{{r{i}}} " + rich(r) + "\n" for i, r in enumerate(refs, 1)) + r"\end{thebibliography}")

    def save(self, path):
        pre = (r"\documentclass[conference]{IEEEtran}" "\n"
               r"\usepackage{amsmath,amssymb,graphicx,booktabs,cite}" "\n"
               r"\usepackage[utf8]{inputenc}" "\n" r"\begin{document}" "\n")
        with open(path, "w", encoding="utf-8") as f:
            f.write(pre + self.head + r"\maketitle" + "\n" + "\n\n".join(self.body) + "\n" + r"\end{document}" + "\n")
