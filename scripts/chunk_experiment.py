"""Required chunk-size experiment: compare target sizes 80, 140, and 250 words.

Measures chunk count and top-K retrieval hit rate (using expected words in retrieved chunks)
without calling the chat LLM, so it runs quickly.

Usage:
    python -m scripts.chunk_experiment path/to/Sound.pdf
"""
import json
import sys
import numpy as np
from app import chunker, config as C, extract, llm


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python -m scripts.chunk_experiment path/to/Sound.pdf")
        sys.exit(1)

    pages = extract.extract_pages(sys.argv[1])
    with open("tests/golden.json", "r", encoding="utf-8") as f:
        gold = [g for g in json.load(f) if not g.get("expect_refusal") and g.get("expect_words")]

    print(f"{'target':>7} {'overlap':>8} {'chunks':>7} {'avg_w':>6} {'ret_hit':>10} {'avg_top':>8}")
    print("-" * 55)

    for target, overlap in [(80, 20), (140, 30), (250, 50)]:
        chunks = chunker.chunk_pages(pages, target_words=target, overlap_words=overlap)
        avg_w = sum(len(c["text"].split()) for c in chunks) / max(len(chunks), 1)
        vecs = np.vstack(
            [
                llm.embed(["search_document: " + c["text"] for c in chunks[i : i + 16]])
                for i in range(0, len(chunks), 16)
            ]
        )

        hits = 0
        top_scores = []
        for g in gold:
            qv = llm.embed(["search_query: " + g["q"]])[0]
            sims = vecs @ qv
            top_idx = np.argsort(-sims)[: C.TOP_K]
            top_scores.append(float(sims[top_idx[0]]))
            joined = " ".join(chunks[i]["text"].lower() for i in top_idx)
            if any(w.lower() in joined for w in g["expect_words"]):
                hits += 1

        print(
            f"{target:>7} {overlap:>8} {len(chunks):>7} {avg_w:>6.1f} "
            f"{f'{hits}/{len(gold)}':>10} {sum(top_scores)/len(top_scores):>8.3f}"
        )


if __name__ == "__main__":
    main()
