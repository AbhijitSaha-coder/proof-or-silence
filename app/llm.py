"""Thin wrappers over Ollama with clean error handling and offline dry-run mode.

Set FAKE_MODELS=1 to use a deterministic keyword-hash embedder and dummy LLM
for plumbing tests without needing Ollama running.
"""
import hashlib
import re
import httpx
import numpy as np
from . import config as C

FAKE_DIM = 256


class LLMServiceError(RuntimeError):
    """Raised when the embedding or chat model backend is unreachable or fails."""


def _fake_embed(text: str) -> np.ndarray:
    v = np.zeros(FAKE_DIM, dtype="float32")
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if len(w) < 3:
            continue
        idx = int(hashlib.md5(w.encode("utf-8")).hexdigest(), 16) % FAKE_DIM
        v[idx] += 1.0
    return v


def _l2_normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


def embed(texts: list[str]) -> np.ndarray:
    """Return L2-normalised float32 matrix of shape (n, d).

    Because vectors are L2-normalised, plain dot product equals cosine similarity.
    Note: callers should prepend 'search_document: ' or 'search_query: ' for
    asymmetric retrieval with nomic-embed-text.
    """
    if not texts:
        return np.zeros((0, FAKE_DIM), dtype="float32")

    if C.FAKE_MODELS:
        m = np.stack([_fake_embed(t) for t in texts])
        return _l2_normalize(m)

    try:
        r = httpx.post(
            f"{C.OLLAMA_URL}/api/embed",
            json={"model": C.EMBED_MODEL, "input": texts},
            timeout=120.0,
        )
        r.raise_for_status()
        payload = r.json()
        embeddings = payload["embeddings"]
    except httpx.TimeoutException as e:
        raise LLMServiceError("Embedding service timed out. Try again or reduce batch size.") from e
    except httpx.ConnectError as e:
        raise LLMServiceError(
            f"Cannot connect to Ollama at {C.OLLAMA_URL}. Is Ollama running ('ollama serve')?"
        ) from e
    except httpx.HTTPStatusError as e:
        raise LLMServiceError(
            f"Ollama embedding error ({e.response.status_code}). "
            f"Make sure '{C.EMBED_MODEL}' is pulled ('ollama pull {C.EMBED_MODEL}')."
        ) from e
    except (KeyError, ValueError) as e:
        raise LLMServiceError(f"Unexpected response from embedding service: {e}") from e

    m = np.array(embeddings, dtype="float32")
    return _l2_normalize(m)


def chat(system: str, user: str) -> str:
    """Send a system + user prompt to Ollama and return the assistant message text."""
    if C.FAKE_MODELS:
        q_match = re.search(r"QUESTION:\s*(.+?)\n\nANSWER:", user, re.DOTALL)
        question = q_match.group(1).strip() if q_match else user[-120:].strip()
        return (
            f"[dry-run mode] Simulated grounded answer for: '{question}'. "
            "Start Ollama with llama3.2:3b and unset FAKE_MODELS for real answers."
        )

    try:
        r = httpx.post(
            f"{C.OLLAMA_URL}/api/chat",
            timeout=180.0,
            json={
                "model": C.CHAT_MODEL,
                "stream": False,
                "options": {"temperature": 0.2, "num_ctx": 4096},
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
        )
        r.raise_for_status()
        return r.json()["message"]["content"].strip()
    except httpx.TimeoutException as e:
        raise LLMServiceError("LLM request timed out. Wait a moment and try again.") from e
    except httpx.ConnectError as e:
        raise LLMServiceError(
            f"Cannot connect to Ollama at {C.OLLAMA_URL}. Is Ollama running ('ollama serve')?"
        ) from e
    except httpx.HTTPStatusError as e:
        raise LLMServiceError(
            f"Ollama chat error ({e.response.status_code}). "
            f"Make sure '{C.CHAT_MODEL}' is pulled ('ollama pull {C.CHAT_MODEL}')."
        ) from e
    except (KeyError, ValueError) as e:
        raise LLMServiceError(f"Unexpected response from chat service: {e}") from e


def check_health() -> dict:
    """Check whether the model backend is reachable and required models are available."""
    if C.FAKE_MODELS:
        return {
            "status": "ok",
            "mode": "fake_models",
            "ollama_reachable": False,
            "chat_model": C.CHAT_MODEL,
            "embed_model": C.EMBED_MODEL,
            "missing_models": [],
        }

    try:
        r = httpx.get(f"{C.OLLAMA_URL}/api/tags", timeout=5.0)
        r.raise_for_status()
        models = [m.get("name", "") for m in r.json().get("models", [])]

        def has_model(target: str) -> bool:
            base = target.split(":")[0]
            return any(m == target or m.startswith(base + ":") or m == base for m in models)

        missing = [m for m in (C.CHAT_MODEL, C.EMBED_MODEL) if not has_model(m)]
        return {
            "status": "ok" if not missing else "degraded",
            "mode": "ollama",
            "ollama_reachable": True,
            "chat_model": C.CHAT_MODEL,
            "embed_model": C.EMBED_MODEL,
            "missing_models": missing,
        }
    except Exception:
        return {
            "status": "degraded",
            "mode": "ollama",
            "ollama_reachable": False,
            "chat_model": C.CHAT_MODEL,
            "embed_model": C.EMBED_MODEL,
            "missing_models": [C.CHAT_MODEL, C.EMBED_MODEL],
        }
