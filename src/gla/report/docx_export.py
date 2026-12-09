"""Minimal Markdown -> DOCX (python-docx) for the final report; pandoc is not available on the laptop.

Handles: # headings, paragraphs, '- ' bullets, '> ' quotes, pipe tables, ![alt](path) images, **bold** / *italic*
inline spans, and skips HTML comments. Enough for reports/final_report.md; not a general Markdown parser.
"""
from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.shared import Inches, Pt

_INLINE = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)")


def _runs(par, text: str):
    for tok in _INLINE.split(text):
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            par.add_run(tok[2:-2]).bold = True
        elif tok.startswith("`") and tok.endswith("`"):
            r = par.add_run(tok[1:-1]); r.font.name = "Consolas"; r.font.size = Pt(9)
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            par.add_run(tok[1:-1]).italic = True
        else:
            par.add_run(tok)


def _table(doc, rows: list[str]):
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    cells = [c for c in cells if not all(re.fullmatch(r":?-{2,}:?", x or "--") for x in c)]
    if not cells:
        return
    ncol = max(len(c) for c in cells)
    t = doc.add_table(rows=len(cells), cols=ncol)
    t.style = "Light Grid Accent 1"
    for i, row in enumerate(cells):
        for j in range(ncol):
            cell = t.cell(i, j); cell.text = ""
            p = cell.paragraphs[0]
            _runs(p, row[j] if j < len(row) else "")
            for r in p.runs:
                r.font.size = Pt(8)
                if i == 0:
                    r.bold = True


def md_to_docx(md_path: Path, out: Path) -> Path:
    md_path, out = Path(md_path), Path(out)
    base = md_path.parent
    text = re.sub(r"<!--.*?-->", "", md_path.read_text(), flags=re.S)
    doc = Document()
    doc.styles["Normal"].font.name = "Calibri"; doc.styles["Normal"].font.size = Pt(10.5)
    lines = text.splitlines(); i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.strip().startswith("|"):
            blk = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                blk.append(lines[i]); i += 1
            _table(doc, blk); continue
        m = re.match(r"^(#{1,4})\s+(.*)", ln)
        img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)", ln.strip())
        if m:
            doc.add_heading(m.group(2).strip(), level=min(len(m.group(1)) - 1, 3))  # '#' = title
        elif img:
            p = (base / img.group(2)).resolve()
            if p.exists():
                doc.add_picture(str(p), width=Inches(6.0))
                if img.group(1):
                    cap = doc.add_paragraph(); _runs(cap, img.group(1)); cap.runs[0].italic = True
        elif ln.startswith("- "):
            _runs(doc.add_paragraph(style="List Bullet"), ln[2:].strip())
        elif ln.startswith("> "):
            _runs(doc.add_paragraph(style="Intense Quote"), ln[2:].strip())
        elif ln.strip():
            _runs(doc.add_paragraph(), ln.strip())
        i += 1
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.docx"); doc.save(tmp); tmp.replace(out)
    return out
