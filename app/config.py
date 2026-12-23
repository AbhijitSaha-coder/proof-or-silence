"""Central configuration loaded from environment variables."""
import os

# Ollama / model settings
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:3b")
FAKE_MODELS = os.getenv("FAKE_MODELS", "0") == "1"  # offline dry-run for tests/plumbing

# Chunking parameters
CHUNK_TARGET_WORDS = int(os.getenv("CHUNK_TARGET_WORDS", "140"))
CHUNK_OVERLAP_WORDS = int(os.getenv("CHUNK_OVERLAP_WORDS", "30"))

# Retrieval & gating thresholds
TOP_K = int(os.getenv("TOP_K", "4"))
MIN_SIM = float(os.getenv("MIN_SIM", "0.60"))  # balanced for short queries + pre-LLM refusal
IMG_MIN_SIM = float(os.getenv("IMG_MIN_SIM", "0.70"))  # tuned via scripts/eval.py for >=90% image accuracy

# Optional extensions (keep defaults conservative and transparent)
ENABLE_HYBRID = os.getenv("ENABLE_HYBRID", "1") == "1"  # blend BM25 with cosine similarity
HYBRID_ALPHA = float(os.getenv("HYBRID_ALPHA", "0.80"))  # weight for cosine similarity
ENABLE_QUERY_REWRITE = os.getenv("ENABLE_QUERY_REWRITE", "0") == "1"  # rewrite follow-up queries
DEDUPE_UPLOADS = os.getenv("DEDUPE_UPLOADS", "1") == "1"  # reuse topicId for identical PDF hash

# Limits & paths
MAX_PDF_MB = int(os.getenv("MAX_PDF_MB", "20"))
DATA_DIR = os.getenv("DATA_DIR", "data")
IMAGES_JSON = os.getenv("IMAGES_JSON", os.path.join(DATA_DIR, "images.json"))
STATIC_IMAGES_DIR = os.getenv("STATIC_IMAGES_DIR", os.path.join("static", "images"))
