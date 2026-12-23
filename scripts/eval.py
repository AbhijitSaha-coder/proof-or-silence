"""Evaluate RAG gating and image retrieval against tests/golden.json.

Usage:
    python -m scripts.eval path/to/Sound.pdf
"""
import json
import sys
import numpy as np
from app import chunker, config as C, extract, images, llm, rag


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python -m scripts.eval path/to/Sound.pdf")
        sys.exit(1)

    pdf_path = sys.argv[1]
    pages = extract.extract_pages(pdf_path)
    chunks = chunker.chunk_pages(
        pages,
        target_words=C.CHUNK_TARGET_WORDS,
        overlap_words=C.CHUNK_OVERLAP_WORDS,
    )
    vecs = np.vstack(
        [
            llm.embed(["search_document: " + c["text"] for c in chunks[i : i + 16]])
            for i in range(0, len(chunks), 16)
        ]
    )

    items = images.load_images()
    img_vecs = images.build_image_index(items)

    with open("tests/golden.json", "r", encoding="utf-8") as f:
        gold = json.load(f)

    ok_ans = 0
    ok_img = 0
    ok_kw = 0
    kw_total = 0

    print(
        f"Config: chunk={C.CHUNK_TARGET_WORDS}/{C.CHUNK_OVERLAP_WORDS} "
        f"TOP_K={C.TOP_K} MIN_SIM={C.MIN_SIM} IMG_MIN_SIM={C.IMG_MIN_SIM} "
        f"HYBRID={C.ENABLE_HYBRID} FAKE={C.FAKE_MODELS}"
    )
    print(f"{'question':55} {'top':>5} {'ground':>7} {'image':>8} status")
    print("-" * 90)

    for g in gold:
        res = rag.answer(g["q"], chunks, vecs)
        img = images.pick_image(g["q"], res["answer"], items, img_vecs, grounded=res["grounded"])
        img_id = img["id"] if img else None

        a_ok = (not res["grounded"]) if g.get("expect_refusal") else res["grounded"]
        i_ok = img_id == g.get("expect_image")

        kw_note = ""
        expect_words = g.get("expect_words")
        if expect_words and not g.get("expect_refusal"):
            kw_total += 1
            ans_lower = res["answer"].lower()
            if any(w.lower() in ans_lower for w in expect_words):
                ok_kw += 1
            else:
                kw_note = " (kw miss)"

        ok_ans += int(a_ok)
        ok_img += int(i_ok)
        status = "OK" if (a_ok and i_ok) else "CHECK"
        print(
            f"{g['q'][:54]:55} {res['top_score']:5.2f} {str(res['grounded']):>7} "
            f"{str(img_id):>8} {status}{kw_note}"
        )

    print("-" * 90)
    print(f"Answer-gating accuracy: {ok_ans}/{len(gold)} ({100 * ok_ans / len(gold):.1f}%)")
    print(f"Image accuracy        : {ok_img}/{len(gold)} ({100 * ok_img / len(gold):.1f}%)")
    if kw_total:
        print(f"Keyword recall        : {ok_kw}/{kw_total} ({100 * ok_kw / kw_total:.1f}%)")


if __name__ == "__main__":
    main()
