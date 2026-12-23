"""Sentence-aware overlapping chunker with page and section metadata."""
import re

SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")
HEAD = re.compile(r"^(\d{1,2}\.\d(?:\.\d)?)\s+([A-Za-z].{2,80})$")


def _words(s: str) -> int:
    return len(s.split())


def chunk_pages(
    pages: list[dict],
    target_words: int = 140,
    overlap_words: int = 30,
) -> list[dict]:
    """Split extracted pages into overlapping chunks that end on sentence boundaries.

    Each chunk records:
    - id: e.g. 'c000'
    - text: cleaned chunk text
    - pages: sorted list of page numbers contributing to this chunk
    - section: nearest preceding numbered section heading (e.g. '11.2 Propagation of Sound')
    """
    chunks: list[dict] = []
    section = "Introduction"
    buf: list[str] = []
    buf_pages: set[int] = set()

    def flush(keep_overlap: bool = True) -> None:
        nonlocal buf, buf_pages
        if not buf:
            return
        text = " ".join(buf).strip()
        if _words(text) >= 15:
            chunks.append(
                {
                    "id": f"c{len(chunks):03d}",
                    "text": text,
                    "pages": sorted(buf_pages),
                    "section": section,
                }
            )
        if not keep_overlap or overlap_words <= 0:
            buf, buf_pages = [], set()
            return

        # Carry tail sentences forward to preserve context across chunk boundaries
        tail: list[str] = []
        n = 0
        for s in reversed(buf):
            n += _words(s)
            tail.insert(0, s)
            if n >= overlap_words:
                break
        # Keep the last page as context hint only if overlap actually carries over
        last_page = max(buf_pages) if (tail and buf_pages) else None
        buf = tail
        buf_pages = {last_page} if last_page is not None else set()

    for p in pages:
        page_num = p["page"]
        lines = p["text"].split("\n")
        units: list[str | tuple[str, str]] = []
        para: list[str] = []

        for ln in lines:
            if HEAD.match(ln):
                if para:
                    units.append(" ".join(para))
                    para = []
                units.append(("H", ln))
            else:
                para.append(ln)
        if para:
            units.append(" ".join(para))

        for u in units:
            if isinstance(u, tuple):
                flush(keep_overlap=False)
                section = u[1]
                continue

            for sent in SENT.split(u):
                sent = sent.strip()
                if not sent:
                    continue

                # Hard-split very long run-on lines (formulas, dense bullet lists)
                if _words(sent) > target_words:
                    words = sent.split()
                    parts = [
                        " ".join(words[i : i + target_words])
                        for i in range(0, len(words), target_words)
                    ]
                else:
                    parts = [sent]

                for part in parts:
                    buf.append(part)
                    buf_pages.add(page_num)
                    if _words(" ".join(buf)) >= target_words:
                        flush(keep_overlap=True)

    flush(keep_overlap=False)
    return chunks
