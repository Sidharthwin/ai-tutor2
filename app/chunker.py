"""Sentence-aware chunking with overlap. Keeps page + section metadata for citations."""
import re

from . import config as C

SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(•])")
# '11.2 Propagation of Sound', '11.2.1 SOUND WAVES ...' (must start with a capital: not '1.5 km?')
NUM_HEAD = re.compile(r"^(\d{1,2}\.\d{1,2}(?:\.\d{1,2})?)\s+([A-Z].{2,80})$")
NAMED_HEAD = re.compile(r"^(What you have learnt|Exercises)$")


def _words(s: str) -> int:
    return len(s.split())


def _is_head(ln: str) -> bool:
    return bool(NUM_HEAD.match(ln) or NAMED_HEAD.match(ln))


def _units(text: str):
    """Join hard-wrapped lines into paragraphs; headings come out as ('H', title)."""
    text = re.sub(r"(?m)^What\nyou have\nlearnt$", "What you have learnt", text)
    lines = text.split("\n")
    units, para, i = [], [], 0
    while i < len(lines):
        ln = lines[i]
        if _is_head(ln):
            if para:
                units.append(" ".join(para))
                para = []
            # headings wrapped onto a second ALL-CAPS line: '11.2.1 SOUND WAVES ARE LONGITUDINAL' + 'WAVES'
            nxt = lines[i + 1] if i + 1 < len(lines) else ""
            if ln.isupper() and nxt.isupper() and not _is_head(nxt) and _words(nxt) <= 3:
                ln += " " + nxt
                i += 1
            units.append(("H", ln))
        else:
            para.append(ln)
        i += 1
    if para:
        units.append(" ".join(para))
    return units


def chunk_pages(pages, target_words=None, overlap_words=None):
    target_words = target_words or C.CHUNK_WORDS
    overlap_words = C.OVERLAP_WORDS if overlap_words is None else overlap_words

    chunks, section = [], "Introduction"
    buf: list[tuple[str, int]] = []  # (sentence, page)

    def flush(carry=True):
        nonlocal buf
        if buf:
            text = " ".join(s for s, _ in buf).strip()
            if _words(text) >= 15:
                chunks.append(
                    {
                        "id": f"c{len(chunks):03d}",
                        "text": text,
                        "pages": sorted({p for _, p in buf}),
                        "section": section,
                    }
                )
        # overlap: carry tail sentences forward so a definition on a boundary survives
        tail, n = [], 0
        if carry:
            for item in reversed(buf):
                n += _words(item[0])
                tail.insert(0, item)
                if n >= overlap_words:
                    break
            if len(tail) == len(buf):  # never carry the whole chunk (would duplicate it)
                tail = []
        buf = tail

    for p in pages:
        for u in _units(p["text"]):
            if isinstance(u, tuple):  # new section: close current chunk, no overlap across sections
                flush(carry=False)
                section = u[1].title() if u[1].isupper() else u[1]
                continue
            for s in SENT.split(u):
                s = s.strip()
                if not s:
                    continue
                # very long 'sentences' (bullet lists, tables) -> hard split by words
                w = s.split()
                for i in range(0, len(w), target_words):
                    buf.append((" ".join(w[i : i + target_words]), p["page"]))
                    if _words(" ".join(x for x, _ in buf)) >= target_words:
                        flush()
    flush(carry=False)
    return chunks
