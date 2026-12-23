"""Image metadata loading, embedding, and relevance selection."""
import json
import os
import numpy as np
from . import config as C, llm


def load_images(path: str | None = None, images_dir: str | None = None) -> list[dict]:
    """Load diagram metadata JSON and verify every referenced image file exists."""
    json_path = path or C.IMAGES_JSON
    img_dir = images_dir or C.STATIC_IMAGES_DIR
    with open(json_path, "r", encoding="utf-8") as f:
        items = json.load(f)
    for it in items:
        img_path = os.path.join(img_dir, it["filename"])
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Missing diagram image: {img_path}")
    return items


def image_text(it: dict) -> str:
    """Text representation embedded for each diagram: title + keywords + description."""
    keywords = ", ".join(it.get("keywords", []))
    return f"search_document: {it['title']}. {keywords}. {it['description']}"


def build_image_index(items: list[dict]) -> np.ndarray:
    """Embed all image descriptions once and return L2-normalised matrix (m, d)."""
    return llm.embed([image_text(it) for it in items])


def pick_image(
    query: str,
    answer_text: str,
    items: list[dict],
    img_vecs: np.ndarray,
    grounded: bool = True,
    min_sim: float | None = None,
    url_prefix: str = "/static/images",
) -> dict | None:
    """Select at most ONE best-matching diagram, or None if not confident.

    Score formula:
        score = 0.6 * cos(query, image) + 0.4 * cos(answer[:500], image) + 0.03 * keyword_hits
    Always returns None when grounded=False (refusal) or best score < IMG_MIN_SIM.
    """
    if not grounded or not items or len(img_vecs) == 0:
        return None

    threshold = C.IMG_MIN_SIM if min_sim is None else min_sim
    qv = llm.embed(["search_query: " + query, "search_query: " + answer_text[:500]])
    sim_q = img_vecs @ qv[0]
    sim_a = img_vecs @ qv[1]
    scores = 0.6 * sim_q + 0.4 * sim_a

    ql = f"{query} {answer_text}".lower()
    for j, it in enumerate(items):
        kw_hits = sum(1 for k in it.get("keywords", []) if k.lower() in ql)
        scores[j] += 0.03 * kw_hits  # small tie-breaker only

    best_idx = int(np.argmax(scores))
    best_score = float(scores[best_idx])
    if best_score < threshold:
        return None

    chosen = items[best_idx]
    return {
        **chosen,
        "url": f"{url_prefix.rstrip('/')}/{chosen['filename']}",
        "score": round(best_score, 3),
    }
