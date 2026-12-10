"""Convert an answer, summary or meeting minutes (Markdown) into a Word report."""
from __future__ import annotations

import io
import re
from datetime import datetime

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt, RGBColor

from .settings import COMPANY

_INLINE = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)")


def _runs(paragraph, text: str) -> None:
    for part in _INLINE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            paragraph.add_run(part[2:-2]).bold = True
        elif part.startswith("`") and part.endswith("`"):
            run = paragraph.add_run(part[1:-1])
            run.font.name = "Consolas"
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            paragraph.add_run(part[1:-1]).italic = True
        else:
            paragraph.add_run(part)


def markdown_to_docx(title: str, markdown: str, appendix_title: str | None = None,
                     appendix: str | None = None, classification: str = "Internal") -> bytes:
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name, style.font.size = "Calibri", Pt(11)
    banner = doc.add_paragraph()
    banner.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = banner.add_run(f"{COMPANY} · {classification.upper()} · generated offline by SecureCorp")
    run.font.size, run.font.color.rgb = Pt(8), RGBColor(0x66, 0x66, 0x66)
    doc.add_heading(title, level=0)
    doc.add_paragraph(datetime.now().strftime("%d %B %Y, %H:%M"))
    lines = markdown.replace("\r", "").split("\n")
    i, in_code, code = 0, False, []
    while i < len(lines):
        line = lines[i]
        if line.strip().startswith("```"):
            if in_code:
                p = doc.add_paragraph()
                r = p.add_run("\n".join(code))
                r.font.name, r.font.size = "Consolas", Pt(9)
                code, in_code = [], False
            else:
                in_code = True
            i += 1
            continue
        if in_code:
            code.append(line)
            i += 1
            continue
        stripped = line.strip()
        if stripped.startswith("|") and i + 1 < len(lines) and re.match(r"^\s*\|?\s*:?-{2,}", lines[i + 1]):
            header = [c.strip() for c in stripped.strip("|").split("|")]
            rows = []
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            table = doc.add_table(rows=1, cols=len(header))
            table.style = "Light Grid Accent 1"
            for j, h in enumerate(header):
                table.rows[0].cells[j].text = h.replace("**", "")
            for row in rows:
                cells = table.add_row().cells
                for j in range(len(header)):
                    cells[j].text = (row[j] if j < len(row) else "").replace("**", "")
            doc.add_paragraph()
            continue
        heading = re.match(r"^(#{1,4})\s+(.*)", stripped)
        if heading:
            doc.add_heading(heading.group(2).replace("**", ""), level=min(len(heading.group(1)), 3))
        elif re.match(r"^[-*•]\s+", stripped):
            _runs(doc.add_paragraph(style="List Bullet"), re.sub(r"^[-*•]\s+", "", stripped))
        elif re.match(r"^\d+[.)]\s+", stripped):
            _runs(doc.add_paragraph(style="List Number"), re.sub(r"^\d+[.)]\s+", "", stripped))
        elif stripped:
            _runs(doc.add_paragraph(), stripped)
        i += 1
    if appendix:
        doc.add_page_break()
        doc.add_heading(appendix_title or "Appendix", level=1)
        for line in appendix.splitlines():
            p = doc.add_paragraph(line)
            p.paragraph_format.space_after = Pt(2)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()
