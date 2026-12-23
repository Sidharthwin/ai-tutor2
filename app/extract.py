"""PDF -> clean text pages (handles 2-column layout, overprinted bold text, headers/footers)."""
import re

import pymupdf

# running headers/footers, bare page numbers, and the 'not to be republished' watermark
NOISE = re.compile(
    r"^(Reprint \d{4}-\d{2}|SCIENCE|SOUND|OUND|\d{1,3}|Chapter|©.*NCERT.*|not to be republished)$",
    re.I,
)


def _dedupe_lines(text: str) -> str:
    """Bold text in this PDF is printed several times ('Fig. 11.7: Fig. 11.7:'). Collapse repeats."""
    out = []
    for ln in (l.strip() for l in text.splitlines()):
        if not ln or NOISE.match(ln):
            continue
        # 'Fig. 11.7: Fig. 11.7:Fig. 11.7: Low pitch...' -> keep one label
        ln = re.sub(r"((?:Fig\.\s*\d+\.\d+:)\s*)(?:Fig\.\s*\d+\.\d+:\s*)+", r"\1", ln)
        if out and ln == out[-1]:
            continue
        out.append(ln)
    return "\n".join(out)


def extract_pages(pdf_path: str) -> list[dict]:
    """Return [{"page": int, "text": str}]. Raises ValueError for unreadable/scanned PDFs."""
    try:
        doc = pymupdf.open(pdf_path)
    except Exception as e:
        raise ValueError("Not a valid PDF (the file could not be opened)") from e
    if doc.page_count == 0:
        raise ValueError("PDF has no pages")

    pages, seen = [], set()
    for i, page in enumerate(doc, start=1):
        mid = page.rect.width / 2
        blocks = [b for b in page.get_text("blocks") if b[6] == 0]  # text blocks only

        # reading order: left column top->bottom, then right column top->bottom
        def key(b):
            col = 0 if b[0] < mid - 20 else 1
            return (col, round(b[1]), b[0])

        blocks.sort(key=key)
        text = _dedupe_lines("\n".join(b[4] for b in blocks))
        # Sound.pdf has page 136 printed twice; skip exact duplicate pages
        if text and text not in seen:
            seen.add(text)
            pages.append({"page": i, "text": text})

    if sum(len(p["text"]) for p in pages) < 200:
        raise ValueError("No extractable text (scanned PDF?). OCR is not supported.")
    return pages
