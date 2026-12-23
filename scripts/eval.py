"""Run the golden set end to end (retrieval + LLM + image pick). Server not required.

Run: python -m scripts.eval Sound.pdf [--chunk-words N] [--quiet]
"""
import argparse
import json
import time

from app import images, rag
from scripts.common import index_pdf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", nargs="?", default="Sound.pdf")
    ap.add_argument("--chunk-words", type=int, default=None)
    ap.add_argument("--quiet", action="store_true", help="hide answer text")
    a = ap.parse_args()

    chunks, vecs = index_pdf(a.pdf, a.chunk_words)
    items = images.load_images()
    iv = images.build_image_index(items)
    with open("tests/golden.json") as f:
        gold = json.load(f)

    ok_gate = ok_words = ok_img = n_words = 0
    t0 = time.time()
    print(f"{len(chunks)} chunks\n{'question':52} top   grounded image    gate words img")
    for g in gold:
        r = rag.answer(g["q"], chunks, vecs, images.match_diagram(g["q"], items, iv))
        img = images.pick_image(g["q"], r["answer"], items, iv, r["grounded"])
        iid = img["id"] if img else None
        refuse = g.get("expect_refusal", False)
        gate = (not r["grounded"]) if refuse else r["grounded"]
        words = None
        if not refuse:
            n_words += 1
            low = r["answer"].lower()
            words = all(w.lower() in low for w in g["expect_words"])
            ok_words += words
        img_ok = iid == g["expect_image"]
        ok_gate += gate
        ok_img += img_ok
        sc = f"{img['score']:.2f}" if img else "    "
        print(
            f"{g['q'][:51]:52} {r['top_score']:.2f}  {str(r['grounded']):8} {str(iid):8} {sc}"
            f"  {'OK ' if gate else 'BAD'}  {'-' if words is None else ('OK ' if words else 'BAD')}  {'OK' if img_ok else 'BAD'}"
        )
        if not a.quiet:
            print("    ->", r["answer"].replace("\n", " ")[:220])
    print(
        f"\nanswer-gating {ok_gate}/{len(gold)}   expected-words {ok_words}/{n_words}   "
        f"image {ok_img}/{len(gold)}   ({time.time() - t0:.0f}s)"
    )


if __name__ == "__main__":
    main()
