"""Per-topic local persistence under data/<topicId>/.

Each topic directory contains:
- chunks.json: list of chunk dicts (id, text, pages, section)
- vectors.npy: L2-normalised float32 embedding matrix of shape (num_chunks, dim)
- meta.json: filename, sha256 hash, page count, chunk count, upload timestamp
"""
import json
import os
from datetime import datetime, timezone
import numpy as np
from . import config as C

_cache: dict[str, tuple[list[dict], np.ndarray]] = {}
_img_cache: dict[str, tuple[list[dict], np.ndarray]] = {}


def tdir(topic_id: str) -> str:
    """Return validated topic directory path. Blocks path traversal attacks."""
    if not topic_id or not topic_id.isalnum():
        raise ValueError("Invalid topicId")
    return os.path.join(C.DATA_DIR, topic_id)


def save(
    topic_id: str,
    chunks: list[dict],
    vectors: np.ndarray,
    filename: str = "document.pdf",
    sha256: str | None = None,
    pages: int = 0,
) -> dict:
    d = tdir(topic_id)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "chunks.json"), "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    np.save(os.path.join(d, "vectors.npy"), vectors)

    meta = {
        "topicId": topic_id,
        "filename": filename,
        "sha256": sha256,
        "pages": pages,
        "chunks": len(chunks),
        "uploadedAt": datetime.now(timezone.utc).isoformat(),
    }
    with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    _cache[topic_id] = (chunks, vectors)
    return meta


def load(topic_id: str) -> tuple[list[dict], np.ndarray] | None:
    d = tdir(topic_id)
    if topic_id in _cache:
        return _cache[topic_id]
    chunks_path = os.path.join(d, "chunks.json")
    vectors_path = os.path.join(d, "vectors.npy")
    if not (os.path.exists(chunks_path) and os.path.exists(vectors_path)):
        return None
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    vectors = np.load(vectors_path)
    _cache[topic_id] = (chunks, vectors)
    return chunks, vectors


def find_by_hash(sha256: str) -> dict | None:
    """Look up an already-ingested topic by its PDF SHA-256 hash."""
    if not os.path.isdir(C.DATA_DIR):
        return None
    for entry in os.listdir(C.DATA_DIR):
        if not entry.isalnum():
            continue
        meta_path = os.path.join(C.DATA_DIR, entry, "meta.json")
        if os.path.exists(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                if meta.get("sha256") == sha256:
                    return meta
            except (json.JSONDecodeError, OSError):
                continue
    return None


def list_topics() -> list[dict]:
    """Return metadata for all persisted topics, newest first."""
    if not os.path.isdir(C.DATA_DIR):
        return []
    topics: list[dict] = []
    for entry in os.listdir(C.DATA_DIR):
        if not entry.isalnum():
            continue
        meta_path = os.path.join(C.DATA_DIR, entry, "meta.json")
        if os.path.exists(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    topics.append(json.load(f))
            except (json.JSONDecodeError, OSError):
                continue
    topics.sort(key=lambda m: m.get("uploadedAt", ""), reverse=True)
    return topics


def save_images(topic_id: str, items: list[dict], vectors: np.ndarray) -> None:
    """Persist per-topic extracted figure metadata and embeddings."""
    d = tdir(topic_id)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "images.json"), "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)
    np.save(os.path.join(d, "image_vectors.npy"), vectors)
    _img_cache[topic_id] = (items, vectors)


def load_images(topic_id: str) -> tuple[list[dict], np.ndarray] | None:
    """Load per-topic extracted figures, or None if this topic uses fallback images."""
    d = tdir(topic_id)
    if topic_id in _img_cache:
        return _img_cache[topic_id]
    meta_path = os.path.join(d, "images.json")
    vec_path = os.path.join(d, "image_vectors.npy")
    if not (os.path.exists(meta_path) and os.path.exists(vec_path)):
        return None
    with open(meta_path, "r", encoding="utf-8") as f:
        items = json.load(f)
    vectors = np.load(vec_path)
    _img_cache[topic_id] = (items, vectors)
    return items, vectors


def clear_cache() -> None:
    """Clear the in-memory cache (useful in tests)."""
    _cache.clear()
    _img_cache.clear()
