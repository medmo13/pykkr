#!/usr/bin/env python3
"""Build a publication-grade PDF of Multiple Scattering from Scratch.

Uses `mystmd build --tex` for the AST-to-LaTeX export, restores all
collapsible `:::{dropdown}` worked exercise solutions (which plain_latex_book
skips as unhandled `details` nodes), upgrades heading hierarchy to a true LaTeX
book (`\\chapter`, `\\section`, `\\subsection`, `\\appendix`) with Chapter 0
numbered cleanly as 0, fixes table wrapping/overprints, running headers,
hyperref bookmarks, and page anchors, applies cohesive textbook styling
matching `book/custom.css`, and compiles with 4 passes of pdfLaTeX + BibTeX.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

BOOK_DIR = Path(__file__).resolve().parent
REPO_DIR = BOOK_DIR.parent
TEX_SRC = BOOK_DIR / "_build" / "tex"
BUILD_DIR = BOOK_DIR / "_build" / "pdf_build"
PDF_OUT_BOOK = BOOK_DIR / "_build" / "pdf" / "Multiple_Scattering_from_Scratch.pdf"
PDF_OUT_ROOT = REPO_DIR / "Multiple_Scattering_from_Scratch.pdf"

CHAPTER_META = [
    ("intro-ch01-beginner.tex", "ch01_beginner.ipynb", "Chapter 1", "Chapter 1 · Beginner · v0.1", "msteal"),
    ("intro-ch02-intermediate.tex", "ch02_intermediate.ipynb", "Chapter 2", "Chapter 2 · Intermediate · v0.2", "msnavy"),
    ("intro-ch03-advanced.tex", "ch03_advanced.ipynb", "Chapter 3", "Chapter 3 · Advanced · v1.0.0", "msplum"),
]

APPENDIX_META = [
    ("intro-appendices.app-a-radial-numerov.tex", "Appendix A"),
    ("intro-appendices.app-b-propagator-rtr.tex", "Appendix B"),
    ("intro-appendices.app-c-lda-dirac-thermal.tex", "Appendix C"),
]

PREAMBLE = r"""\documentclass[a4paper,11pt,oneside]{book}
\usepackage[top=2.1cm, bottom=2.1cm, left=2.0cm, right=2.0cm, headheight=24pt]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage{microtype}
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{amsthm}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{array}
\usepackage{graphicx}
\usepackage[export]{adjustbox}
\usepackage{caption}
\usepackage{natbib}
\usepackage{xcolor}
\usepackage{enumitem}
\usepackage{xurl}
\usepackage{fvextra}
\usepackage[most]{tcolorbox}
\usepackage{fancyhdr}
\usepackage{hyperref}

% Safe Unicode definitions for prose and verbatim blocks under pdfLaTeX
\DeclareUnicodeCharacter{00C5}{\AA}
\DeclareUnicodeCharacter{00B7}{\ensuremath{\cdot}}
\DeclareUnicodeCharacter{00D7}{\ensuremath{\times}}
\DeclareUnicodeCharacter{00B1}{\ensuremath{\pm}}
\DeclareUnicodeCharacter{00B2}{\ensuremath{^2}}
\DeclareUnicodeCharacter{00B3}{\ensuremath{^3}}
\DeclareUnicodeCharacter{00B0}{\ensuremath{^\circ}}
\DeclareUnicodeCharacter{2013}{--}
\DeclareUnicodeCharacter{2014}{---}
\DeclareUnicodeCharacter{2212}{\ensuremath{-}}
\DeclareUnicodeCharacter{2192}{\ensuremath{\rightarrow}}
\DeclareUnicodeCharacter{2194}{\ensuremath{\leftrightarrow}}
\DeclareUnicodeCharacter{2264}{\ensuremath{\leq}}
\DeclareUnicodeCharacter{2265}{\ensuremath{\geq}}
\DeclareUnicodeCharacter{2248}{\ensuremath{\approx}}
\DeclareUnicodeCharacter{221E}{\ensuremath{\infty}}
\DeclareUnicodeCharacter{2026}{\ldots}
\DeclareUnicodeCharacter{03B1}{\ensuremath{\alpha}}
\DeclareUnicodeCharacter{03B2}{\ensuremath{\beta}}
\DeclareUnicodeCharacter{03B3}{\ensuremath{\gamma}}
\DeclareUnicodeCharacter{03B4}{\ensuremath{\delta}}
\DeclareUnicodeCharacter{03B5}{\ensuremath{\varepsilon}}
\DeclareUnicodeCharacter{03B8}{\ensuremath{\theta}}
\DeclareUnicodeCharacter{03BA}{\ensuremath{\kappa}}
\DeclareUnicodeCharacter{03BB}{\ensuremath{\lambda}}
\DeclareUnicodeCharacter{03BC}{\ensuremath{\mu}}
\DeclareUnicodeCharacter{03C0}{\ensuremath{\pi}}
\DeclareUnicodeCharacter{03C1}{\ensuremath{\rho}}
\DeclareUnicodeCharacter{03C3}{\ensuremath{\sigma}}
\DeclareUnicodeCharacter{03C4}{\ensuremath{\tau}}
\DeclareUnicodeCharacter{03C6}{\ensuremath{\phi}}
\DeclareUnicodeCharacter{0394}{\ensuremath{\Delta}}
\DeclareUnicodeCharacter{03A3}{\ensuremath{\Sigma}}
\DeclareUnicodeCharacter{0393}{\ensuremath{\Gamma}}
\DeclareUnicodeCharacter{2113}{\ensuremath{\ell}}
\DeclareUnicodeCharacter{210F}{\ensuremath{\hbar}}
\DeclareUnicodeCharacter{2080}{\ensuremath{_0}}
\DeclareUnicodeCharacter{2081}{\ensuremath{_1}}
\DeclareUnicodeCharacter{2082}{\ensuremath{_2}}
\DeclareUnicodeCharacter{2083}{\ensuremath{_3}}
\DeclareUnicodeCharacter{2084}{\ensuremath{_4}}
\DeclareUnicodeCharacter{2085}{\ensuremath{_5}}
\DeclareUnicodeCharacter{2086}{\ensuremath{_6}}
\DeclareUnicodeCharacter{2087}{\ensuremath{_7}}
\DeclareUnicodeCharacter{2088}{\ensuremath{_8}}
\DeclareUnicodeCharacter{2089}{\ensuremath{_9}}
\DeclareUnicodeCharacter{208A}{\ensuremath{_+}}
\DeclareUnicodeCharacter{208B}{\ensuremath{_-}}
\DeclareUnicodeCharacter{221A}{\ensuremath{\sqrt{\phantom{x}}}}
\DeclareUnicodeCharacter{2019}{'}
\DeclareUnicodeCharacter{2018}{`}
\DeclareUnicodeCharacter{201C}{``}
\DeclareUnicodeCharacter{201D}{''}

\setlist[itemize]{noitemsep, topsep=3pt}
\setlist[enumerate]{itemsep=2pt, topsep=3pt}
\setlength{\emergencystretch}{3em}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}

% Textbook color palette matching pykkr.plotting.PALETTE and book/custom.css
\definecolor{msnavy}{HTML}{1B365D}
\definecolor{msteal}{HTML}{0E7C7B}
\definecolor{mstealbg}{HTML}{F0F9F9}
\definecolor{msamber}{HTML}{D97706}
\definecolor{msplum}{HTML}{7C3AED}
\definecolor{mscrimson}{HTML}{C0392B}
\definecolor{mssoft}{HTML}{F4F7FA}
\definecolor{mscode}{HTML}{F6F8FA}
\definecolor{msborder}{HTML}{CBD5E1}
\definecolor{msslatesub}{HTML}{475569}

\hypersetup{
  colorlinks=true,
  linkcolor=msnavy,
  citecolor=msteal,
  urlcolor=msplum,
  pdftitle={Multiple Scattering from Scratch},
  pdfauthor={Mohammed},
  pdfsubject={Photoelectron Diffraction in Python from v0.1 to v1.3.0},
  pdfkeywords={photoelectron diffraction, multiple scattering, XPD, PhD, KKR, Python, GPU},
  bookmarksnumbered=true,
  bookmarksopen=false
}

% Clean PDF bookmark strings so math tokens do not emit hyperref warnings
\pdfstringdefDisableCommands{%
  \def\ell{l}%
  \def\hbar{hbar}%
  \def\alpha{alpha}%
  \def\beta{beta}%
  \def\gamma{gamma}%
  \def\delta{delta}%
  \def\varepsilon{eps}%
  \def\epsilon{eps}%
  \def\theta{theta}%
  \def\kappa{kappa}%
  \def\lambda{lambda}%
  \def\mu{mu}%
  \def\pi{pi}%
  \def\rho{rho}%
  \def\sigma{sigma}%
  \def\tau{tau}%
  \def\phi{phi}%
  \def\varphi{phi}%
  \def\omega{omega}%
  \def\Delta{Delta}%
  \def\Sigma{Sigma}%
  \def\Gamma{Gamma}%
  \def\Omega{Omega}%
  \def\to{->}%
  \def\rightarrow{->}%
  \def\leftrightarrow{<->}%
  \def\mapsto{->}%
  \def\approx{~}%
  \def\leq{<=}%
  \def\geq{>=}%
  \def\neq{!=}%
  \def\times{x}%
  \def\cdot{.}%
  \def\pm{+/-}%
  \def\infty{inf}%
  \def\partial{d}%
  \def\nabla{grad}%
  \def\mathrm#1{#1}%
  \def\mathbf#1{#1}%
  \def\boldsymbol#1{#1}%
  \def\mathcal#1{#1}%
  \def\text#1{#1}%
  \def\texttt#1{#1}%
  \def\textbf#1{#1}%
  \def\textit#1{#1}%
  \def\emph#1{#1}%
  \def\tilde#1{#1}%
  \def\hat#1{#1}%
  \def\bar#1{#1}%
  \def\vec#1{#1}%
  \def\overline#1{#1}%
  \def\underline#1{#1}%
  \def\frac#1#2{(#1/#2)}%
  \def\sqrt#1{sqrt(#1)}%
  \def\left{}%
  \def\right{}%
  \def\AA{A}%
  \def\,{ }%
  \def\;{ }%
  \def\!{}%
  \def\quad{ }%
  \def\qquad{ }%
  \def\ { }%
  \def\${}%
  \def\circ{o}%
}

\bibliographystyle{abbrvnat}

% Pill badge helper for chapter level indicators
\newcommand{\chapterbadge}[2]{%
  \noindent\tcbox[on line, arc=3pt, colback=#1!12, colframe=#1, boxrule=0.6pt,
    left=6pt, right=6pt, top=2.5pt, bottom=2.5pt]{%
    \sffamily\bfseries\footnotesize\color{#1}#2}\par\vspace{8pt}%
}

% Style MyST admonitions (exported as `framed`) as modern breakable callouts
\newenvironment{framed}{%
  \begin{tcolorbox}[
    enhanced, breakable,
    colback=mssoft,
    colframe=msnavy,
    boxrule=0pt,
    leftrule=3.5pt,
    arc=2pt,
    left=10pt, right=10pt, top=6pt, bottom=6pt,
    before skip=8pt, after skip=8pt
  ]
}{%
  \end{tcolorbox}
}

% Style restored worked-exercise solutions
\newtcolorbox{solutionbox}[1]{
  enhanced, breakable,
  colback=mstealbg,
  colframe=msteal,
  boxrule=0.4pt,
  leftrule=3.2pt,
  arc=2pt,
  fonttitle=\sffamily\bfseries\small,
  title={#1},
  left=9pt, right=9pt, top=5pt, bottom=5pt,
  before skip=6pt, after skip=10pt
}

% Style code / output verbatim blocks so long lines wrap cleanly
\RecustomVerbatimEnvironment{verbatim}{Verbatim}{
  fontsize=\footnotesize,
  breaklines=true,
  breakanywhere=true,
  breaksymbolleft={},
  frame=leftline,
  framerule=2pt,
  rulecolor=\color{msborder},
  framesep=6pt
}

% Clean pandoc tightlist helper (used inside restored dropdown solutions)
\providecommand{\tightlist}{%
  \setlength{\itemsep}{1pt}\setlength{\parskip}{0pt}}

% Running headers and footers with explicit short chapter marks
\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\sffamily\footnotesize\color{msslatesub}\nouppercase{\leftmark}}
\fancyhead[R]{\sffamily\footnotesize\color{msnavy}\thepage}
\renewcommand{\headrulewidth}{0.4pt}
\renewcommand{\headrule}{\hbox to\headwidth{\color{msborder}\leaders\hrule height \headrulewidth\hfill}}
% Keep chaptermark/sectionmark from clobbering explicit short \markboth headers
\renewcommand{\chaptermark}[1]{}
\renewcommand{\sectionmark}[1]{}

% Number equations within chapters (0.1, 1.1, 2.1, 3.1, A.1, B.1, C.1)
\numberwithin{equation}{chapter}

% Clean caption appearance
\captionsetup{font=small, labelfont={bf,color=msnavy}, skip=6pt}

\begin{document}
\sloppy

\hypersetup{pageanchor=false}
\pagenumbering{gobble}
\begin{titlepage}
  \vspace*{2.0cm}
  {\color{msteal}\rule{\linewidth}{2.2pt}}\\[1.0cm]
  {\sffamily\bfseries\fontsize{30}{36}\selectfont\color{msnavy} Multiple Scattering\\[4pt] from Scratch\par}
  \vspace{0.45cm}
  {\sffamily\Large\color{msslatesub} Photoelectron Diffraction in Python\\[3pt] from \texttt{v0.1} to \texttt{v1.3.0}\par}
  \vspace{0.5cm}
  {\sffamily\large\bfseries\color{msnavy} Mohammed\par}
  \vspace{0.65cm}
  {\color{msamber}\rule{5.5cm}{1.8pt}}\\[0.95cm]
  {\sffamily\large\color{msnavy}
    A Student-Friendly Textbook with Executable Code,\\[3pt]
    VESTA-Grade 3D Crystal Visuals, CPU/GPU Plugins,\\[3pt]
    Mathematical Appendices, and Verified Experimental Benchmarks\par}
  \vfill
  \begin{tcolorbox}[enhanced, colback=mssoft, colframe=msborder, boxrule=0.6pt, arc=3pt, left=14pt, right=14pt, top=10pt, bottom=10pt]
    \sffamily\small
    \textbf{\color{msnavy}Inside This Edition (\texttt{v1.3.0})}\\[5pt]
    \textcolor{msteal}{\textbf{Chapter 0 (\texttt{v1.3.0}, Setup):}} Cross-platform Python environment, CUDA GPU guide, Colab, and 5-line smoke test.\\
    \textcolor{msteal}{\textbf{Chapter 1 (\texttt{v0.1}, Beginner):}} Single-atom radial solver, 3D clusters, stereograms, and CO \texttt{C 1s} experiment.\\
    \textcolor{msnavy}{\textbf{Chapter 2 (\texttt{v0.2}, Intermediate):}} Kohn--Sham LDA, muffin-tin potentials, GMRES, thermal damping, Sb/Ag(111) \& PhD.\\
    \textcolor{msplum}{\textbf{Chapter 3 (\texttt{v1.0.0}, Advanced):}} Exact axial \texttt{R-T-R}, RTX A500 GPU plugins, Dirac/CDAD, MoS$_2$, Ag(001), Au$_2$Sn.\\
    \textcolor{msslatesub}{\textbf{Appendices A--C \& Bibliography:}} Complete line-by-line derivations and 43 verified references.
  \end{tcolorbox}
  \vspace{0.6cm}
  {\sffamily\footnotesize\color{msslatesub} Built with MyST Book (\texttt{mystmd}), \texttt{pykkr v1.3.0}, and pdfLaTeX \hfill December 2026}
\end{titlepage}

\frontmatter
\hypersetup{pageanchor=true}
\pagenumbering{roman}
\markboth{Contents}{Contents}
\tableofcontents
\clearpage

\mainmatter
\pagenumbering{arabic}
\include{intro-index}
__CH00_INCLUDE__
\include{intro-ch01-beginner}
\include{intro-ch02-intermediate}
\include{intro-ch03-advanced}

\appendix
\include{intro-appendices.app-a-radial-numerov}
\include{intro-appendices.app-b-propagator-rtr}
\include{intro-appendices.app-c-lda-dirac-thermal}

\backmatter
\include{intro-bibliography}
\clearpage
\markboth{Bibliography}{Bibliography}
\addcontentsline{toc}{chapter}{Bibliography}
\bibliography{main}

\end{document}
"""


def run_cmd(cmd: list[str], cwd: Path, *, check: bool = True) -> subprocess.CompletedProcess[str]:
    res = subprocess.run(cmd, cwd=cwd, text=True, errors="replace", capture_output=True)
    if check and res.returncode != 0:
        raise RuntimeError(
            f"Command failed ({res.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{res.stdout[-2500:]}\nSTDERR:\n{res.stderr[-2500:]}"
        )
    return res


def extract_dropdowns(notebook_path: Path) -> list[tuple[str, str]]:
    """Extract all `:::{dropdown} Title ... :::` blocks from a notebook in order."""
    nb = json.loads(notebook_path.read_text(encoding="utf-8"))
    found: list[tuple[str, str]] = []
    pattern = re.compile(r"^:::\{dropdown\}\s*([^\n]+)\n(.*?)\n:::\s*$", re.MULTILINE | re.DOTALL)
    for cell in nb["cells"]:
        if cell.get("cell_type") == "markdown":
            src = "".join(cell.get("source", []))
            for match in pattern.finditer(src):
                title = match.group(1).strip()
                body = match.group(2).strip()
                found.append((title, body))
    return found


def markdown_to_latex(md_text: str) -> str:
    """Convert a dropdown markdown body to clean LaTeX via pandoc."""
    md_text = re.sub(r"([^\n])\n(\s*[-*]\s+)", r"\1\n\n\2", md_text)
    res = subprocess.run(
        ["pandoc", "--from=markdown+tex_math_dollars+pipe_tables+fenced_code_blocks", "--to=latex", "--no-highlight"],
        input=md_text,
        text=True,
        capture_output=True,
        check=True,
    )
    tex = res.stdout
    tex = tex.replace(r"\begin{Shaded}", "").replace(r"\end{Shaded}", "")
    tex = tex.replace(r"\begin{Highlighting}[]", r"\begin{verbatim}").replace(r"\end{Highlighting}", r"\end{verbatim}")
    tex = tex.replace(r"\begin{longtable}[]", r"\begin{center}\begin{tabular}")
    tex = tex.replace(r"\end{longtable}", r"\end{tabular}\end{center}")
    tex = re.sub(r"\\label\{[^}]*\}", "", tex)
    return tex.strip()


def clean_badge_prefix(tex: str) -> str:
    """Remove raw inline badge text emitted right above a chapter's top \\section{...}."""
    idx = tex.find(r"\section{")
    if idx != -1 and idx < 600:
        tex = tex[idx:]
    return tex


def promote_headings(tex: str, *, unnumbered: bool = False) -> str:
    """Promote MyST's top-level \\section -> \\chapter, \\subsection -> \\section, etc."""
    if unnumbered:
        repl = [
            (r"\paragraph{", "<<<SUBSUB>>>"),
            (r"\subsubsection{", "<<<SUB>>>"),
            (r"\subsection{", "<<<SEC>>>"),
            (r"\section{", "<<<CH>>>"),
        ]
        target = {
            "<<<CH>>>": r"\chapter*{",
            "<<<SEC>>>": r"\section*{",
            "<<<SUB>>>": r"\subsection*{",
            "<<<SUBSUB>>>": r"\subsubsection*{",
        }
    else:
        repl = [
            (r"\paragraph{", "<<<SUBSUB>>>"),
            (r"\subsubsection{", "<<<SUB>>>"),
            (r"\subsection{", "<<<SEC>>>"),
            (r"\section{", "<<<CH>>>"),
        ]
        target = {
            "<<<CH>>>": r"\chapter{",
            "<<<SEC>>>": r"\section{",
            "<<<SUB>>>": r"\subsection{",
            "<<<SUBSUB>>>": r"\subsubsection{",
        }
    for old, ph in repl:
        tex = tex.replace(old, ph)
    for ph, new in target.items():
        tex = tex.replace(ph, new)
    return tex


def upgrade_graphics(tex: str) -> str:
    """Expand figures nicely and guard against overflowing page width/height."""
    return re.sub(
        r"\\includegraphics\[width=0\.7\\linewidth\]\{([^}]+)\}",
        r"\\begin{center}\\includegraphics[width=0.92\\linewidth,max height=0.72\\textheight,keepaspectratio]{\1}\\end{center}",
        tex,
    )


def strip_manual_chapter_prefix(tex: str) -> str:
    """Strip redundant 'Chapter N ...:' or 'Appendix X:' prefix inside \\chapter{...}."""
    tex = re.sub(
        r"\\chapter\{\s*(?:Chapter\s+\d+(?:\s*\([^)]*\))?:|Appendix\s+[A-C]:)\s*",
        r"\\chapter{",
        tex,
        count=1,
    )
    return tex


def _find_matching_brace(text: str, open_idx: int) -> int:
    depth = 0
    i = open_idx
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text):
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _tex_to_bookmark_text(raw: str) -> str:
    """Convert a LaTeX heading title into clean ASCII/plain text for PDF bookmarks."""
    s = raw
    # Replace common math macros before stripping braces/commands
    repls = [
        (r"\\ell\b", "l"),
        (r"\\hbar\b", "hbar"),
        (r"\\alpha\b", "alpha"),
        (r"\\beta\b", "beta"),
        (r"\\gamma\b", "gamma"),
        (r"\\delta\b", "delta"),
        (r"\\varepsilon\b", "eps"),
        (r"\\epsilon\b", "eps"),
        (r"\\theta\b", "theta"),
        (r"\\kappa\b", "kappa"),
        (r"\\lambda\b", "lambda"),
        (r"\\mu\b", "mu"),
        (r"\\pi\b", "pi"),
        (r"\\rho\b", "rho"),
        (r"\\sigma\b", "sigma"),
        (r"\\tau\b", "tau"),
        (r"\\phi\b", "phi"),
        (r"\\varphi\b", "phi"),
        (r"\\omega\b", "omega"),
        (r"\\Delta\b", "Delta"),
        (r"\\Sigma\b", "Sigma"),
        (r"\\Gamma\b", "Gamma"),
        (r"\\Omega\b", "Omega"),
        (r"\\rightarrow\b", "->"),
        (r"\\to\b", "->"),
        (r"\\leftrightarrow\b", "<->"),
        (r"\\mapsto\b", "->"),
        (r"\\approx\b", "~"),
        (r"\\leq\b", "<="),
        (r"\\geq\b", ">="),
        (r"\\neq\b", "!="),
        (r"\\times\b", "x"),
        (r"\\cdot\b", "."),
        (r"\\pm\b", "+/-"),
        (r"\\infty\b", "inf"),
        (r"\\partial\b", "d"),
        (r"\\AA\b", "Ang"),
        (r"\\textsuperscript\{([^}]*)\}", r"^\1"),
        (r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1/\2)"),
        (r"\\sqrt\{([^{}]*)\}", r"sqrt(\1)"),
        (r"\\(?:mathrm|mathbf|boldsymbol|mathcal|text|texttt|textbf|textit|emph|tilde|hat|bar|vec|overline|underline)\{([^{}]*)\}", r"\1"),
        (r"\\(?:left|right|quad|qquad|,|;|!)", " "),
        (r"\\&", "and"),
        (r"\\#", ""),
        (r"\\_", r"\\_"),
        (r"\\%", "%"),
        (r"\\-", ""),
    ]
    for pat, rep in repls:
        s = re.sub(pat, rep, s)
    # Remove any remaining inline math delimiters & formatting braces
    s = s.replace("$", "")
    # Repeatedly strip simple remaining LaTeX commands (preserving \_)
    s = s.replace(r"\_", "<<<USCORE>>>")
    s = re.sub(r"\\[a-zA-Z]+", "", s)
    s = s.replace("_", "<<<USCORE>>>").replace("<<<USCORE>>>", r"\_")
    s = s.replace("&", "and").replace("#", "").replace("~", " ").replace("^", "")
    s = s.replace("{", "").replace("}", "")
    s = s.replace("---", " - ").replace("--", "-")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def clean_heading_bookmarks(tex: str) -> str:
    """Wrap headings containing math/formatting macros in \\texorpdfstring{...}{...}."""
    cmd_re = re.compile(r"\\(chapter|section|subsection|subsubsection)(\*?)\{")
    out: list[str] = []
    pos = 0
    while True:
        m = cmd_re.search(tex, pos)
        if not m:
            out.append(tex[pos:])
            break
        open_idx = m.end() - 1
        close_idx = _find_matching_brace(tex, open_idx)
        if close_idx == -1:
            out.append(tex[pos:])
            break
        inner = tex[open_idx + 1 : close_idx]
        out.append(tex[pos : m.start()])
        if ("$" in inner or "\\" in inner or "_" in inner or "^" in inner) and r"\texorpdfstring" not in inner:
            plain = _tex_to_bookmark_text(inner)
            # Use optional short TOC title only? No, keep TOC identical via \texorpdfstring
            out.append(f"\\{m.group(1)}{m.group(2)}{{\\texorpdfstring{{{inner}}}{{{plain}}}}}")
        else:
            out.append(tex[m.start() : close_idx + 1])
        pos = close_idx + 1
    return "".join(out)


def _add_texttt_breaks(text: str) -> str:
    """Insert \\allowbreak{} after underscores, dots, slashes, and commas inside \\texttt{...}."""
    def repl(m: re.Match[str]) -> str:
        inner = m.group(1)
        inner = inner.replace(r"\_", r"\_\allowbreak{}")
        inner = inner.replace(".", r".\allowbreak{}")
        inner = inner.replace("/", r"/\allowbreak{}")
        inner = inner.replace(",", r",\allowbreak{}")
        return f"\\texttt{{{inner}}}"

    # Match \texttt{...} with up to one nested brace pair (e.g. \{phd,metrics\})
    return re.sub(r"\\texttt\{((?:[^{}]|\\\{|\\\}|\{[^{}]*\})*)\}", repl, text)


def _choose_column_widths(body: str, ncols: int) -> list[float] | None:
    """Assign custom proportional widths for known wide tables to avoid overprints."""
    if ncols == 5 and "load\\_co\\_adachi2012" in body:
        return [0.16, 0.19, 0.21, 0.25, 0.19]  # Ch. 1 Roadmap
    if ncols == 4 and "pykkr.observables." in body:
        return [0.17, 0.19, 0.34, 0.30]  # Ch. 2 Upgrade table
    if ncols == 5 and "src/pykkr/atoms/lda.py" in body:
        return [0.27, 0.12, 0.24, 0.19, 0.18]  # App. C Unit Boundary table
    if ncols >= 5 and ("MsSpec" in body or "EDAC" in body or "FEFF" in body):
        if ncols == 6:
            return [0.16, 0.17, 0.17, 0.17, 0.16, 0.17]
        if ncols == 5:
            return [0.19, 0.20, 0.21, 0.20, 0.20]
    return None


def fix_tables(tex: str) -> str:
    """Make all tabular p{...} tables ragged-right, breakable, and proportionally sized."""
    tab_re = re.compile(
        r"\\begin\{tabular\}\{((?:p\{\\dimexpr\s*[0-9.]+\\linewidth-2\\tabcolsep\})+)\}(.*?)\\end\{tabular\}",
        re.DOTALL,
    )

    def repl(m: re.Match[str]) -> str:
        colspec_raw = m.group(1)
        body = m.group(2)
        widths = [float(w) for w in re.findall(r"([0-9.]+)\\linewidth", colspec_raw)]
        ncols = len(widths)
        custom = _choose_column_widths(body, ncols)
        if custom is not None:
            widths = custom
        new_spec = "".join(
            rf">{{\raggedright\arraybackslash}}p{{\dimexpr {w:.3f}\linewidth-2\tabcolsep}}"
            for w in widths
        )
        body = _add_texttt_breaks(body)
        if ncols >= 5:
            return f"{{\\footnotesize\\setlength{{\\tabcolsep}}{{3.5pt}}\\begin{{tabular}}{{{new_spec}}}{body}\\end{{tabular}}}}"
        if ncols == 4:
            return f"{{\\small\\setlength{{\\tabcolsep}}{{4pt}}\\begin{{tabular}}{{{new_spec}}}{body}\\end{{tabular}}}}"
        return f"\\begin{{tabular}}{{{new_spec}}}{body}\\end{{tabular}}"

    return tab_re.sub(repl, tex)


def fix_prose_double_hyphens(tex: str) -> str:
    """Safely replace stray ' - -' prose range glitches with '--' outside verbatim/math."""
    parts = re.split(
        r"(\\begin\{verbatim\}.*?\\end\{verbatim\}|\\begin\{equation\*?\}.*?\\end\{equation\*?\}|"
        r"\\begin\{align\*?\}.*?\\end\{align\*?\}|\\begin\{gather\*?\}.*?\\end\{gather\*?\}|\$[^$]*\$)",
        tex,
        flags=re.DOTALL,
    )
    for i in range(0, len(parts), 2):
        seg = parts[i]
        # Replace numeric/word range artifacts like "4 - -15" or "x - -z" or " - -"
        seg = re.sub(r"([0-9A-Za-z])\s*-\s*-\s*([0-9A-Za-z])", r"\1--\2", seg)
        seg = seg.replace(" - -", "--")
        parts[i] = seg
    # Also fix \text{ - -} inside inline math safely (e.g. $50\text{ - -}100\ \text{eV}$)
    for i in range(1, len(parts), 2):
        if parts[i].startswith("$"):
            parts[i] = parts[i].replace(r"\text{ - -}", r"\text{--}")
    return "".join(parts)


def inject_solutions(tex: str, dropdowns: list[tuple[str, str]]) -> tuple[str, int]:
    """Insert each worked-exercise solutionbox right before the next Exercise or section."""
    if not dropdowns:
        return tex, 0

    ex_matches = list(re.finditer(r"\\subsection\{Exercise\s+\d+", tex))
    if len(ex_matches) != len(dropdowns):
        blocks = []
        for title, body in dropdowns:
            t_tex = markdown_to_latex(title).replace("\n", " ")
            b_tex = markdown_to_latex(body)
            blocks.append(f"\\begin{{solutionbox}}{{{t_tex}}}\n{b_tex}\n\\end{{solutionbox}}")
        return tex + "\n\n" + "\n\n".join(blocks) + "\n", len(blocks)

    inserted = 0
    for idx in range(len(ex_matches) - 1, -1, -1):
        start = ex_matches[idx].end()
        if idx + 1 < len(ex_matches):
            end = ex_matches[idx + 1].start()
        else:
            nxt_sec = re.search(r"\\(?:section|chapter)\{", tex[start:])
            end = start + nxt_sec.start() if nxt_sec else len(tex)
        title, body = dropdowns[idx]
        t_tex = markdown_to_latex(title).replace("\n", " ")
        b_tex = markdown_to_latex(body)
        sol_block = f"\n\\begin{{solutionbox}}{{{t_tex}}}\n{b_tex}\n\\end{{solutionbox}}\n\n"
        tex = tex[:end] + sol_block + tex[end:]
        inserted += 1
    return tex, inserted


def _postprocess_common(tex: str) -> str:
    tex = fix_prose_double_hyphens(tex)
    # Safely wrap bare \rightarrow / \leftarrow / \leftrightarrow emitted outside math/verbatim
    parts = re.split(
        r"(\\begin\{verbatim\}.*?\\end\{verbatim\}|\\begin\{equation\*?\}.*?\\end\{equation\*?\}|"
        r"\\begin\{align\*?\}.*?\\end\{align\*?\}|\\begin\{gather\*?\}.*?\\end\{gather\*?\}|"
        r"\\\[.*?\\\]|\\\(.*?\\\)|\$[^$]*\$)",
        tex,
        flags=re.DOTALL,
    )
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(r"(?<!\\ensuremath\{)\\(rightarrow|leftarrow|leftrightarrow)\b", r"\\ensuremath{\\\1}", parts[i])
    tex = "".join(parts)
    tex = fix_tables(tex)
    tex = clean_heading_bookmarks(tex)
    # Remove any accidental raw literal `:::{dropdown}` text
    tex = tex.replace(r"\texttt{:::\{dropdown\}}", "collapsible dropdown")
    tex = tex.replace(":::{dropdown}", "collapsible dropdown")
    return tex


def transform_book() -> None:
    if BUILD_DIR.exists():
        shutil.rmtree(BUILD_DIR)
    shutil.copytree(TEX_SRC, BUILD_DIR)

    # Preface (unnumbered chapter with explicit TOC line and short running header)
    idx_path = BUILD_DIR / "intro-index.tex"
    idx_tex = promote_headings(idx_path.read_text(encoding="utf-8"), unnumbered=True)
    idx_tex = idx_tex.replace(
        r"\chapter*{Welcome to Multiple Scattering from Scratch}",
        "\\clearpage\n\\markboth{Preface}{Preface}\n\\chapter*{Preface}\\addcontentsline{toc}{chapter}{Preface}",
        1,
    )
    idx_tex = idx_tex.replace(r"\begin{table}", r"\begin{table}[h]")
    idx_tex = re.sub(
        r"Chapter (\d) · (Beginner|Intermediate|Advanced|Setup) · (v[\d.]+)\s+",
        r"\\textbf{Chapter \1 (\3, \2)} --- ",
        idx_tex,
    )
    idx_tex = _postprocess_common(idx_tex)
    idx_path.write_text(idx_tex, encoding="utf-8")

    # Chapter 0 (Setup & Installation) numbered cleanly as Chapter 0
    ch00_candidates = [BUILD_DIR / "intro-ch00-setup.tex"] + sorted(BUILD_DIR.glob("*ch00*.tex"))
    ch00_path = next((p for p in ch00_candidates if p.exists()), None)
    ch00_include = ""
    if ch00_path is not None:
        ch00_tex = ch00_path.read_text(encoding="utf-8")
        ch00_tex = clean_badge_prefix(ch00_tex)
        ch00_tex = promote_headings(ch00_tex, unnumbered=False)
        ch00_tex = strip_manual_chapter_prefix(ch00_tex)
        ch00_tex = upgrade_graphics(ch00_tex)
        # Drop duplicate raw badge text & redundant `\section{Chapter 0: ...}` emitted from frontmatter+H1
        ch00_tex = re.sub(r"\nChapter 0 · Setup · [^\n]+\n", "\n", ch00_tex)
        ch00_tex = re.sub(r"\n\\section\{Chapter 0:[^}]*\}\n", "\n", ch00_tex)
        m_ch0 = re.search(r"\\chapter\{[^\n]+\}", ch00_tex)
        if m_ch0:
            header_block = (
                "\n\\markboth{Chapter 0}{Chapter 0}\n"
                "\\chapterbadge{msteal}{Chapter 0 · Setup · v1.3.0}\n"
            )
            ch00_tex = ch00_tex[: m_ch0.end()] + header_block + ch00_tex[m_ch0.end() :]
        ch00_tex = _postprocess_common(ch00_tex)
        ch00_path.write_text(ch00_tex, encoding="utf-8")
        ch00_include = f"\\setcounter{{chapter}}{{-1}}\n\\include{{{ch00_path.stem}}}"
        print(f"Prepared {ch00_path.name} as Chapter 0")
    else:
        print("Warning: Chapter 0 tex file not found in _build/tex; building without Chapter 0.")

    # Chapters 1, 2, 3
    total_solutions = 0
    for tex_name, nb_name, short_mark, badge_text, badge_color in CHAPTER_META:
        path = BUILD_DIR / tex_name
        tex = path.read_text(encoding="utf-8")
        tex = clean_badge_prefix(tex)
        tex = promote_headings(tex, unnumbered=False)
        tex = strip_manual_chapter_prefix(tex)
        tex = upgrade_graphics(tex)
        m_ch = re.search(r"\\chapter\{[^\n]+\}", tex)
        if m_ch:
            badge = f"\n\\markboth{{{short_mark}}}{{{short_mark}}}\n\\chapterbadge{{{badge_color}}}{{{badge_text}}}\n"
            tex = tex[: m_ch.end()] + badge + tex[m_ch.end() :]
        dropdowns = extract_dropdowns(BOOK_DIR / nb_name)
        tex, n_ins = inject_solutions(tex, dropdowns)
        total_solutions += n_ins
        tex = _postprocess_common(tex)
        path.write_text(tex, encoding="utf-8")
        print(f"Prepared {tex_name}: {n_ins} worked solutions restored")

    # Appendices A, B, C
    for tex_name, short_mark in APPENDIX_META:
        path = BUILD_DIR / tex_name
        tex = path.read_text(encoding="utf-8")
        tex = clean_badge_prefix(tex)
        tex = promote_headings(tex, unnumbered=False)
        tex = strip_manual_chapter_prefix(tex)
        tex = upgrade_graphics(tex)
        tex = re.sub(r"\nAppendix [A-C] · [^\n]+\n", "\n", tex)
        m_ch = re.search(r"\\chapter\{[^\n]+\}", tex)
        if m_ch:
            mark = f"\n\\markboth{{{short_mark}}}{{{short_mark}}}\n"
            tex = tex[: m_ch.end()] + mark + tex[m_ch.end() :]
        tex = _postprocess_common(tex)
        path.write_text(tex, encoding="utf-8")
        print(f"Prepared {tex_name}")

    # Master bibliography guide (unnumbered, explicit running header)
    bib_path = BUILD_DIR / "intro-bibliography.tex"
    bib_tex = promote_headings(bib_path.read_text(encoding="utf-8"), unnumbered=True)
    bib_tex = bib_tex.replace(
        r"\chapter*{Master Bibliography}",
        "\\clearpage\n\\markboth{Master Bibliography Guide}{Master Bibliography Guide}\n"
        "\\chapter*{Master Bibliography Guide}\\addcontentsline{toc}{chapter}{Master Bibliography Guide}",
        1,
    )
    bib_tex = _postprocess_common(bib_tex)
    bib_path.write_text(bib_tex, encoding="utf-8")

    # Protect hyphenated lowercase given name so BibTeX does not misparse "ichi" as von-particle
    bib_raw = (BOOK_DIR / "references.bib").read_text(encoding="utf-8")
    bib_raw = bib_raw.replace("author  = {Jun-ichi Adachi and", "author  = {Adachi, Jun-ichi and")
    (BUILD_DIR / "main.bib").write_text(bib_raw, encoding="utf-8")

    # Write custom master driver
    master = PREAMBLE.replace("__CH00_INCLUDE__", ch00_include)
    (BUILD_DIR / "Multiple_Scattering_from_Scratch.tex").write_text(master, encoding="utf-8")
    print(f"Total restored worked solutions: {total_solutions}")


def compile_pdf() -> None:
    job = "Multiple_Scattering_from_Scratch"
    tex_file = f"{job}.tex"
    print("Pass 1/5: pdflatex...")
    run_cmd(["pdflatex", "-interaction=nonstopmode", tex_file], BUILD_DIR, check=False)
    print("Pass 2/5: bibtex...")
    bib_res = run_cmd(["bibtex", job], BUILD_DIR, check=False)
    bib_errors = [ln for ln in bib_res.stdout.splitlines() if "error message" in ln.lower() or ln.startswith("I couldn't")]
    if bib_res.returncode != 0 or bib_errors:
        print("BibTeX warnings/errors:\n", bib_res.stdout[-1500:])
    print("Pass 3/5: pdflatex...")
    run_cmd(["pdflatex", "-interaction=nonstopmode", tex_file], BUILD_DIR, check=False)
    print("Pass 4/5: pdflatex...")
    run_cmd(["pdflatex", "-interaction=nonstopmode", tex_file], BUILD_DIR, check=False)
    print("Pass 5/5: pdflatex...")
    run_cmd(["pdflatex", "-interaction=nonstopmode", tex_file], BUILD_DIR, check=False)

    log_text = (BUILD_DIR / f"{job}.log").read_text(encoding="utf-8", errors="replace")
    errors = [ln for ln in log_text.splitlines() if ln.startswith("! ")]
    undef_cites = re.findall(r"Citation `([^']+)' on page \d+ undefined", log_text)
    undef_refs = re.findall(r"Reference `([^']+)' on page \d+ undefined", log_text)
    missing_chars = re.findall(r"Missing character: There is no ([^\n]+)", log_text)
    fancyhdr_warns = re.findall(r"Package fancyhdr Warning:[^\n]+", log_text)
    hyperref_warns = re.findall(r"Package hyperref Warning:[^\n]+", log_text)
    overfulls = re.findall(r"Overfull \\hbox \(([0-9.]+)pt too wide\)[^\n]+", log_text)
    overfull_gt10 = [float(x) for x in overfulls if float(x) > 10.0]
    rerun_warns = re.findall(r"Label\(s\) may have changed", log_text)
    dup_dests = re.findall(r"destination with the same identifier[^\n]+", log_text)

    print(f"LaTeX errors       : {len(errors)}")
    for e in errors[:20]:
        print("  ", e)
    print(f"BibTeX errors      : {len(bib_errors)}")
    print(f"Undefined cites    : {len(set(undef_cites))} {sorted(set(undef_cites))[:10]}")
    print(f"Undefined refs     : {len(set(undef_refs))} {sorted(set(undef_refs))[:10]}")
    print(f"Missing characters : {len(missing_chars)} {sorted(set(missing_chars))[:10]}")
    print(f"fancyhdr warnings  : {len(fancyhdr_warns)}")
    print(f"hyperref warnings  : {len(hyperref_warns)}")
    print(f"dup destinations   : {len(dup_dests)}")
    print(f"rerun warnings     : {len(rerun_warns)}")
    print(f"Overfull \\hbox     : {len(overfulls)} total, {len(overfull_gt10)} > 10 pt")
    if overfull_gt10:
        for ln in log_text.splitlines():
            m = re.search(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", ln)
            if m and float(m.group(1)) > 10.0:
                print("  ", ln)

    built_pdf = BUILD_DIR / f"{job}.pdf"
    if not built_pdf.exists():
        raise RuntimeError("PDF was not generated!")

    PDF_OUT_BOOK.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(built_pdf, PDF_OUT_BOOK)
    shutil.copy2(built_pdf, PDF_OUT_ROOT)
    print(f"Saved PDF: {PDF_OUT_BOOK} ({PDF_OUT_BOOK.stat().st_size / 1e6:.2f} MB)")
    print(f"Saved PDF: {PDF_OUT_ROOT} ({PDF_OUT_ROOT.stat().st_size / 1e6:.2f} MB)")


def main() -> None:
    print("Exporting LaTeX via mystmd...")
    if TEX_SRC.exists():
        shutil.rmtree(TEX_SRC)
    run_cmd(["npx", "--yes", "mystmd", "build", "--tex"], BOOK_DIR, check=True)
    transform_book()
    compile_pdf()


if __name__ == "__main__":
    main()
