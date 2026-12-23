"""PDF -> clean text pages.

Handles common textbook PDF artifacts found in NCERT chapters like Sound.pdf:
- Two-column layouts (left column top->bottom, then right column top->bottom)
- Overprinted bold text ('SOUND SOUND SOUND', repeated figure captions)
- Running headers/footers ('Reprint 2025-26', 'SCIENCE', bare page numbers)
"""
import os
import re
import pymupdf

NOISE = re.compile(r"^(Reprint \d{4}-\d{2}|SCIENCE|SOUND|OUND|\d{1,3})$", re.IGNORECASE)
FIG_CAPTION = re.compile(r"^Fig(?:ure)?\.?\s*(\d+\.\d+)\s*:\s*(.+)", re.IGNORECASE)
OVERPRINT_FIG = re.compile(r"^(?:Fig(?:ure)?\.?\s*\d+(?:\.\d+)?\s*[:.]\s*)+", re.IGNORECASE)
STOPWORDS = {
    "the", "and", "for", "are", "but", "not", "this", "that", "with", "from",
    "into", "shown", "fig", "figure", "shows", "show", "using", "used", "when",
}


def _dedupe_lines(text: str) -> str:
    """Drop empty lines, running headers/footers, and consecutive duplicates."""
    out: list[str] = []
    for raw in text.splitlines():
        ln = raw.strip()
        if not ln or NOISE.match(ln):
            continue
        if out and ln == out[-1]:
            continue
        out.append(ln)
    return "\n".join(out)


def extract_pages(pdf_path: str) -> list[dict]:
    """Return list of {"page": int, "text": str} in human reading order.

    Raises ValueError for invalid, empty, or image-only (scanned) PDFs.
    """
    try:
        doc = pymupdf.open(pdf_path)
    except Exception as e:
        raise ValueError(f"Not a valid PDF: {e}") from e

    if doc.page_count == 0:
        doc.close()
        raise ValueError("PDF has no pages.")

    pages: list[dict] = []
    try:
        for i, page in enumerate(doc, start=1):
            mid = page.rect.width / 2
            # block tuple: (x0, y0, x1, y1, text, block_no, block_type); type 0 == text
            blocks = [b for b in page.get_text("blocks") if b[6] == 0]

            def sort_key(b):
                # Wide title blocks starting on the left stay in column 0
                col = 0 if b[0] < mid - 20 else 1
                return (col, round(b[1]), b[0])

            blocks.sort(key=sort_key)
            raw_text = "\n".join(b[4] for b in blocks)
            clean_text = _dedupe_lines(raw_text)
            if clean_text:
                pages.append({"page": i, "text": clean_text})
    finally:
        doc.close()

    total_chars = sum(len(p["text"]) for p in pages)
    if total_chars < 200:
        raise ValueError("No extractable text found (scanned/image-only PDF?). OCR is not supported.")

    return pages


def _clean_caption(raw: str, fig_id: str) -> str:
    """Collapse whitespace and repeated overprinted 'Fig. X.Y:' prefixes."""
    txt = " ".join(raw.split())
    txt = OVERPRINT_FIG.sub("", txt).strip(" :.-")
    return f"Fig. {fig_id}: {txt}" if txt else f"Fig. {fig_id}"


def _extract_keywords(caption: str) -> list[str]:
    words = re.findall(r"[a-zA-Z]{3,}", caption.lower())
    seen: list[str] = []
    for w in words:
        if w not in STOPWORDS and w not in seen:
            seen.append(w)
    return seen[:12]


def extract_figures(pdf_path: str, out_dir: str, dpi: int = 150) -> list[dict]:
    """Auto-extract real diagrams (vector + raster) from any PDF using caption boxes.

    Finds 'Fig. X.Y: ...' captions, crops the figure region directly above each caption
    (staying within its column unless the caption spans both columns), and saves PNGs
    into out_dir. Returns a list of image metadata dicts ready for embedding.
    """
    os.makedirs(out_dir, exist_ok=True)
    doc = pymupdf.open(pdf_path)
    items: list[dict] = []
    seen_fig_ids: set[str] = set()

    try:
        for pno, page in enumerate(doc, start=1):
            pw, ph = page.rect.width, page.rect.height
            mid = pw / 2
            text_blocks = [b for b in page.get_text("blocks") if b[6] == 0]

            for b in text_blocks:
                raw = " ".join(b[4].split())
                m = FIG_CAPTION.match(raw)
                if not m:
                    continue
                fig_id = m.group(1)
                if fig_id in seen_fig_ids:
                    continue

                # Determine whether this figure spans both columns or lives in one column
                cap_x0, cap_y0, cap_x1, cap_y1 = b[0], b[1], b[2], b[3]
                is_wide = (cap_x1 - cap_x0) > pw * 0.52
                if is_wide:
                    x0, x1 = 24.0, pw - 24.0
                elif cap_x0 < mid - 20:
                    x0, x1 = 24.0, mid - 4.0
                else:
                    x0, x1 = mid + 4.0, pw - 24.0

                # Walk upward from caption to find the nearest body-text block in the same column
                top_y = max(36.0, cap_y0 - 220.0)
                for ob in text_blocks:
                    if ob is b:
                        continue
                    ob_x0, ob_y0, ob_x1, ob_y1 = ob[0], ob[1], ob[2], ob[3]
                    overlaps_x = (min(ob_x1, x1) - max(ob_x0, x0)) > 20.0
                    ob_txt = " ".join(ob[4].split())
                    is_above = ob_y1 < cap_y0 - 15.0 and ob_y1 > top_y
                    # Stop at substantial prose paragraphs (skip tiny diagram labels)
                    if overlaps_x and is_above and len(ob_txt) > 55 and not FIG_CAPTION.match(ob_txt):
                        top_y = ob_y1 + 4.0

                # Include the caption itself at the bottom for clarity
                bot_y = min(ph - 20.0, cap_y1 + 8.0)
                if bot_y - top_y < 55.0:
                    continue

                clip = pymupdf.Rect(x0, top_y, x1, bot_y)
                pix = page.get_pixmap(clip=clip, dpi=dpi, alpha=False)
                filename = f"fig_{fig_id.replace('.', '_')}.png"
                pix.save(os.path.join(out_dir, filename))

                caption = _clean_caption(raw, fig_id)
                seen_fig_ids.add(fig_id)
                items.append(
                    {
                        "id": f"fig_{fig_id.replace('.', '_')}",
                        "filename": filename,
                        "title": caption[:110] + ("..." if len(caption) > 110 else ""),
                        "keywords": _extract_keywords(caption),
                        "description": f"{caption} (from page {pno}).",
                        "page": pno,
                    }
                )
    finally:
        doc.close()

    return items
