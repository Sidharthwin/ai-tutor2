"""Image metadata, image embeddings, and picking at most ONE relevant image per answer."""
import json
import os

import numpy as np

from . import config as C, llm


def load_images(path=None):
    path = path or C.IMAGES_JSON
    with open(path) as f:
        items = json.load(f)
    for it in items:
        if not os.path.exists(os.path.join(C.IMAGES_DIR, it["filename"])):
            raise FileNotFoundError(f"missing image file {it['filename']}")
    return items


def image_text(it) -> str:
    """What we embed for each image: title + keywords + description."""
    return f"search_document: {it['title']}. {', '.join(it['keywords'])}. {it['description']}"


def build_image_index(items) -> np.ndarray:
    return llm.embed([image_text(i) for i in items])


def match_diagram(query, items, img_vecs):
    """Return the diagram whose description strongly matches the QUESTION alone, else None.

    Used as extra study material in the prompt (some facts, e.g. 'sitar strings vibrate',
    live only in the diagrams, not in the PDF text)."""
    if not items:
        return None
    s = img_vecs @ llm.embed(["search_query: " + query])[0]
    j = int(np.argmax(s))
    return {**items[j], "score": float(s[j])} if s[j] >= C.DIAGRAM_GATE else None


def score_images(query, answer_text, items, img_vecs) -> np.ndarray:
    """Score = 0.6*sim(question) + 0.4*sim(answer) + 0.03 per keyword hit (tie-breaker)."""
    qv = llm.embed(["search_query: " + query, "search_query: " + answer_text[:500]])
    s = 0.6 * (img_vecs @ qv[0]) + 0.4 * (img_vecs @ qv[1])
    text = (query + " " + answer_text).lower()
    for j, it in enumerate(items):
        s[j] += 0.03 * sum(k.lower() in text for k in it["keywords"])
    return s


def pick_image(query, answer_text, items, img_vecs, grounded=True):
    """Return ONE best image dict, or None. A wrong picture is worse than no picture."""
    if not grounded or not items:
        return None
    s = score_images(query, answer_text, items, img_vecs)
    j = int(np.argmax(s))
    if s[j] < C.IMG_MIN_SIM:
        return None
    return {**items[j], "url": f"/static/images/{items[j]['filename']}", "score": round(float(s[j]), 3)}
