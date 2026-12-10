"""Turn company files into searchable text sections, structured tables and images to OCR.

Supported: Word (.docx), PowerPoint (.pptx), Excel (.xlsx/.xlsm), CSV, PDF (text or scanned),
images (.png/.jpg/.jpeg/.webp/.bmp/.tif/.tiff, printed or handwritten), TXT, Markdown, HTML, JSON.
"""
from __future__ import annotations

import csv
import html
import io
import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import List, Tuple

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif"}
SUPPORTED = {".docx", ".pptx", ".xlsx", ".xlsm", ".csv", ".pdf", ".txt", ".md", ".html", ".htm", ".json"} | IMAGE_EXT
WORDS_PER_PAGE = 450


class ExtractionError(ValueError):
    pass


@dataclass
class Extracted:
    kind: str
    sections: List[Tuple[str, str]] = field(default_factory=list)   # (location label, text)
    tables: List[dict] = field(default_factory=list)                 # {"name", "columns", "rows"}
    images: List[Tuple[str, bytes]] = field(default_factory=list)    # (location label, image bytes)
    pages_to_ocr: List[Tuple[str, bytes]] = field(default_factory=list)
    page_count: int = 0


def _cell(value):
    if value is None:
        return ""
    if isinstance(value, (datetime, date)):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _fmt(value) -> str:
    if isinstance(value, float):
        return f"{int(value):,}" if value.is_integer() else f"{value:,.2f}"
    if isinstance(value, int) and not isinstance(value, bool) and abs(value) >= 10000:
        return f"{value:,}"
    return str(value)


def _table_from_rows(name: str, rows: List[list]) -> dict | None:
    rows = [[_cell(c) for c in r] for r in rows]
    rows = [r for r in rows if any(str(c).strip() for c in r)]
    if len(rows) < 2:
        return None
    # header = first row with at least two text cells
    header_index = next((i for i, r in enumerate(rows[:10])
                         if sum(isinstance(c, str) and c.strip() != "" for c in r) >= 2), 0)
    header = [str(c).strip() or f"Column{j + 1}" for j, c in enumerate(rows[header_index])]
    seen = {}
    for j, h in enumerate(header):
        if h in seen:
            header[j] = f"{h}_{j + 1}"
        seen[h] = 1
    body = []
    for r in rows[header_index + 1:]:
        r = list(r) + [""] * (len(header) - len(r))
        body.append(r[:len(header)])
    used = [j for j in range(len(header)) if any(str(r[j]).strip() for r in body)]
    header = [header[j] for j in used]
    body = [[r[j] for j in used] for r in body]
    return {"name": name, "columns": header, "rows": body} if header and body else None


def table_sections(table: dict, rows_per_section: int = 15) -> List[Tuple[str, str]]:
    """Rows become self-describing lines so retrieval can find any single value."""
    cols, rows = table["columns"], table["rows"]
    out = []
    for start in range(0, len(rows), rows_per_section):
        part = rows[start:start + rows_per_section]
        lines = [f"Table '{table['name']}' (columns: {', '.join(cols)})"]
        for offset, row in enumerate(part, start + 1):
            pairs = "; ".join(f"{c}: {_fmt(v)}" for c, v in zip(cols, row) if str(v).strip() != "")
            lines.append(f"Row {offset}: {pairs}")
        out.append((f"{table['name']} rows {start + 1}-{start + len(part)}", "\n".join(lines)))
    return out


def table_profile(table: dict) -> str:
    """A short statistical summary (totals, ranges, categories) that answers aggregate questions."""
    cols, rows = table["columns"], table["rows"]
    lines = [f"Summary of table '{table['name']}': {len(rows)} rows, columns: {', '.join(cols)}."]
    numeric, categorical = [], []
    for j, c in enumerate(cols):
        values = [r[j] for r in rows if str(r[j]).strip() != ""]
        nums = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if values and len(nums) >= 0.8 * len(values):
            numeric.append((c, nums))
        elif values:
            distinct = sorted({str(v) for v in values})
            if len(distinct) <= 25:
                categorical.append((j, c, distinct))
    for c, nums in numeric:
        lines.append(f"Column {c}: total {_fmt(float(sum(nums)))}, average {_fmt(sum(nums) / len(nums))}, "
                     f"min {_fmt(min(nums))}, max {_fmt(max(nums))}.")
    for j, c, distinct in categorical[:3]:
        lines.append(f"Column {c} values: {', '.join(distinct)}.")
        for nc, _ in numeric[:3]:
            k = cols.index(nc)
            totals = {}
            for r in rows:
                if isinstance(r[k], (int, float)):
                    totals[str(r[j])] = totals.get(str(r[j]), 0) + r[k]
            if totals:
                parts = ", ".join(f"{key} {_fmt(float(v))}" for key, v in sorted(totals.items(), key=lambda x: -x[1]))
                lines.append(f"Total {nc} by {c}: {parts}.")
    return "\n".join(lines)


def _docx(path: Path, ex: Extracted, want_images: bool) -> None:
    from docx import Document
    from docx.oxml.ns import qn
    doc = Document(str(path))
    heading, buffer, words = "Beginning", [], 0
    ex_sections = ex.sections

    def flush():
        if buffer:
            ex_sections.append((f"Section: {heading}", "\n".join(buffer)))
            buffer.clear()

    table_no = 0
    body = doc.element.body
    paragraphs = {p._p: p for p in doc.paragraphs}
    tables = {t._tbl: t for t in doc.tables}
    for child in body.iterchildren():
        if child.tag == qn("w:p") and child in paragraphs:
            p = paragraphs[child]
            text = p.text.strip()
            if not text:
                continue
            style = (p.style.name or "").lower() if p.style is not None else ""
            words += len(text.split())
            if style.startswith("heading") or style == "title":
                flush()
                heading = text[:120]
                buffer.append(text)
            else:
                buffer.append(text)
                if sum(len(b.split()) for b in buffer) > 900:
                    flush()
        elif child.tag == qn("w:tbl") and child in tables:
            table_no += 1
            rows = [[cell.text.strip() for cell in row.cells] for row in tables[child].rows]
            for r in rows:
                for i, v in enumerate(r):
                    cleaned = v.replace(",", "").replace("$", "").replace("USD", "").strip()
                    if re.fullmatch(r"-?\d+(\.\d+)?", cleaned):
                        r[i] = float(cleaned) if "." in cleaned else int(cleaned)
            t = _table_from_rows(f"{path.stem} › Table {table_no} ({heading[:40]})", rows)
            if t and len(t["columns"]) >= 3:   # key/value boxes are text, not data tables
                ex.tables.append(t)
            words += sum(len(str(c).split()) for r in rows for c in r)
            buffer.append("\n".join(" | ".join(str(c) for c in r) for r in rows))
    flush()
    ex.page_count = max(1, round(words / WORDS_PER_PAGE))
    if want_images:
        for rel in doc.part.rels.values():
            if "image" in rel.reltype:
                try:
                    blob = rel.target_part.blob
                    if len(blob) > 15_000:
                        ex.images.append((f"Embedded image {len(ex.images) + 1}", blob))
                except Exception:
                    pass


def _pptx(path: Path, ex: Extracted, want_images: bool) -> None:
    from pptx import Presentation
    from pptx.enum.shapes import MSO_SHAPE_TYPE
    prs = Presentation(str(path))

    def walk(shapes, number, lines):
        for shape in shapes:
            if getattr(shape, "has_text_frame", False) and shape.text_frame.text.strip():
                lines.append(shape.text_frame.text.strip())
            if getattr(shape, "has_table", False):
                rows = [[cell.text.strip() for cell in row.cells] for row in shape.table.rows]
                lines.append("\n".join(" | ".join(r) for r in rows))
                t = _table_from_rows(f"{path.stem} › Slide {number} table", rows)
                if t:
                    ex.tables.append(t)
            if getattr(shape, "has_chart", False):
                try:
                    chart = shape.chart
                    cats = list(chart.plots[0].categories)
                    for series in chart.plots[0].series:
                        lines.append(f"Chart series {series.name}: " +
                                     ", ".join(f"{c}={v}" for c, v in zip(cats, series.values)))
                except Exception:
                    pass
            if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
                walk(shape.shapes, number, lines)
            elif want_images and shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                try:
                    if len(shape.image.blob) > 15_000:
                        ex.images.append((f"Slide {number} picture", shape.image.blob))
                except Exception:
                    pass

    for number, slide in enumerate(prs.slides, 1):
        lines: List[str] = []
        walk(slide.shapes, number, lines)
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame.text.strip():
            lines.append("Speaker notes: " + slide.notes_slide.notes_text_frame.text.strip())
        if lines:
            ex.sections.append((f"Slide {number}", "\n".join(lines)))
    ex.page_count = len(prs.slides)


def _xlsx(path: Path, ex: Extracted) -> None:
    from openpyxl import load_workbook
    wb = load_workbook(str(path), read_only=True, data_only=True)
    for ws in wb.worksheets:
        rows = [list(r) for r in ws.iter_rows(values_only=True)]
        t = _table_from_rows(f"{path.stem} › {ws.title}", rows)
        if t:
            ex.tables.append(t)
    wb.close()
    for t in ex.tables:
        ex.sections.append((f"{t['name']} summary", table_profile(t)))
        ex.sections.extend(table_sections(t))
    ex.page_count = max(1, sum(len(t["rows"]) for t in ex.tables) // 40)


def _csv(path: Path, ex: Extracted) -> None:
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    rows = list(csv.reader(io.StringIO(text)))
    for r in rows:
        for i, v in enumerate(r):
            cleaned = v.replace(",", "").strip()
            if re.fullmatch(r"-?\d+(\.\d+)?", cleaned):
                r[i] = float(cleaned) if "." in cleaned else int(cleaned)
    t = _table_from_rows(path.stem, rows)
    if t:
        ex.tables.append(t)
        ex.sections.append((f"{t['name']} summary", table_profile(t)))
        ex.sections.extend(table_sections(t))
    ex.page_count = max(1, len(rows) // 40)


def _has_image(page) -> bool:
    try:
        import pypdfium2.raw as raw
        return any(obj.type == raw.FPDF_PAGEOBJ_IMAGE for obj in page.get_objects())
    except Exception:
        return True


def _pdf(path: Path, ex: Extracted, ocr: bool, max_ocr_pages: int) -> None:
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(str(path))
    ex.page_count = len(pdf)
    for i in range(len(pdf)):
        page = pdf[i]
        text = page.get_textpage().get_text_range().strip()
        if text:
            ex.sections.append((f"Page {i + 1}", text))
        if len(text) < 40 and ocr and len(ex.pages_to_ocr) < max_ocr_pages and _has_image(page):
            image = page.render(scale=2.0).to_pil()
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            ex.pages_to_ocr.append((f"Page {i + 1} (scanned)", buf.getvalue()))
    pdf.close()


def extract(path: Path | str, *, ocr: bool = True, ocr_embedded_images: bool = True,
            max_ocr_pages: int = 60) -> Extracted:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise ExtractionError(f"Unsupported file type {suffix}. Supported: " + ", ".join(sorted(SUPPORTED)))
    ex = Extracted(kind=suffix.lstrip("."))
    try:
        if suffix == ".docx":
            _docx(path, ex, ocr and ocr_embedded_images)
        elif suffix == ".pptx":
            _pptx(path, ex, ocr and ocr_embedded_images)
        elif suffix in (".xlsx", ".xlsm"):
            _xlsx(path, ex)
        elif suffix == ".csv":
            _csv(path, ex)
        elif suffix == ".pdf":
            _pdf(path, ex, ocr, max_ocr_pages)
        elif suffix in IMAGE_EXT:
            ex.kind = "image"
            ex.pages_to_ocr.append(("Image", path.read_bytes()))
            ex.page_count = 1
        else:
            raw = path.read_text(encoding="utf-8", errors="replace")
            if suffix in (".html", ".htm"):
                raw = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
                raw = html.unescape(re.sub(r"<[^>]+>", " ", raw))
            elif suffix == ".json":
                raw = json.dumps(json.loads(raw), ensure_ascii=False, indent=1)
            paragraphs = [p.strip() for p in re.split(r"\n\s*\n", raw) if p.strip()]
            buf, n = [], 0
            for p in paragraphs:
                buf.append(p)
                if sum(len(b.split()) for b in buf) > 700:
                    n += 1
                    ex.sections.append((f"Part {n}", "\n\n".join(buf)))
                    buf = []
            if buf:
                ex.sections.append((f"Part {n + 1}", "\n\n".join(buf)))
            ex.page_count = max(1, len(raw.split()) // WORDS_PER_PAGE)
    except ExtractionError:
        raise
    except Exception as exc:
        raise ExtractionError(f"Could not read {path.name}: {exc}") from exc
    if not ex.sections and not ex.pages_to_ocr and not ex.images:
        raise ExtractionError("No text could be extracted from this file.")
    return ex
