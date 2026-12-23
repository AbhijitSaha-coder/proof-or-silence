"""FastAPI backend for the RAG-based AI Tutor with automatic image retrieval."""
import hashlib
import os
import tempfile
import uuid
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import chunker, config as C, extract, images, llm, rag, store

app = FastAPI(
    title="AI Tutor (RAG + Images)",
    description="Upload a chapter PDF, ask grounded questions, and receive a relevant diagram inline.",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory="static"), name="static")

IMAGES = images.load_images()
IMG_VECS: np.ndarray | None = None  # built lazily so server starts even if Ollama is cold


class ChatMessage(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(max_length=1000)


class ChatIn(BaseModel):
    topicId: str = Field(min_length=1, max_length=64)
    question: str = Field(min_length=2, max_length=500)
    history: list[ChatMessage] = Field(default_factory=list)


@app.get("/")
def home():
    return FileResponse("static/index.html")


@app.get("/health")
def health():
    return {
        **llm.check_health(),
        "images_loaded": len(IMAGES),
        "hybrid_enabled": C.ENABLE_HYBRID,
        "query_rewrite_enabled": C.ENABLE_QUERY_REWRITE,
        "min_sim": C.MIN_SIM,
        "img_min_sim": C.IMG_MIN_SIM,
    }


@app.get("/topics")
def list_topics():
    return store.list_topics()


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    filename = file.filename or "document.pdf"
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are accepted.")

    data = await file.read()
    max_bytes = C.MAX_PDF_MB * 1024 * 1024
    if len(data) > max_bytes:
        raise HTTPException(status_code=413, detail=f"PDF is larger than {C.MAX_PDF_MB} MB.")
    if not data.startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="File is not a real PDF (invalid magic bytes).")

    # Optional upload deduplication: identical PDF returns existing topicId
    sha256 = hashlib.sha256(data).hexdigest()
    if C.DEDUPE_UPLOADS:
        existing = store.find_by_hash(sha256)
        if existing is not None:
            return {
                "topicId": existing["topicId"],
                "filename": existing["filename"],
                "pages": existing["pages"],
                "chunks": existing["chunks"],
                "deduped": True,
            }

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(data)
        tmp_path = tmp.name

    topic_id = uuid.uuid4().hex[:12]
    try:
        pages = extract.extract_pages(tmp_path)
        extracted_figs = extract.extract_figures(
            tmp_path, os.path.join(store.tdir(topic_id), "images")
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

    chunks = chunker.chunk_pages(
        pages,
        target_words=C.CHUNK_TARGET_WORDS,
        overlap_words=C.CHUNK_OVERLAP_WORDS,
    )
    if not chunks:
        raise HTTPException(status_code=422, detail="No usable text chunks found in PDF.")

    try:
        vecs = []
        for i in range(0, len(chunks), 16):  # batch to stay within model limits
            batch = ["search_document: " + c["text"] for c in chunks[i : i + 16]]
            vecs.append(llm.embed(batch))
        matrix = np.vstack(vecs)
        if extracted_figs:
            fig_vecs = images.build_image_index(extracted_figs)
            store.save_images(topic_id, extracted_figs, fig_vecs)
    except llm.LLMServiceError as e:
        raise HTTPException(status_code=503, detail=str(e))

    store.save(topic_id, chunks, matrix, filename=filename, sha256=sha256, pages=len(pages))
    return {
        "topicId": topic_id,
        "filename": filename,
        "pages": len(pages),
        "chunks": len(chunks),
        "images": len(extracted_figs),
        "deduped": False,
    }


@app.post("/chat")
def chat(body: ChatIn):
    global IMG_VECS
    try:
        loaded = store.load(body.topicId)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid topicId.")
    if loaded is None:
        raise HTTPException(status_code=404, detail="Unknown topicId — upload a PDF first.")

    question = body.question.strip()
    if len(question) < 2:
        raise HTTPException(status_code=422, detail="Question cannot be empty or whitespace.")

    chunks, vecs = loaded
    history = [m.model_dump() for m in body.history] if body.history else None

    try:
        res = rag.answer(question, chunks, vecs, history=history)
        topic_imgs = store.load_images(body.topicId)
        if topic_imgs is not None:
            img_items, img_vecs = topic_imgs
            url_prefix = f"/topic-image/{body.topicId}"
        else:
            if IMG_VECS is None:
                IMG_VECS = images.build_image_index(IMAGES)
            img_items, img_vecs = IMAGES, IMG_VECS
            url_prefix = "/static/images"
        img = images.pick_image(
            question,
            res["answer"],
            img_items,
            img_vecs,
            grounded=res["grounded"],
            url_prefix=url_prefix,
        )
    except llm.LLMServiceError as e:
        raise HTTPException(status_code=503, detail=str(e))

    return {
        "answer": res["answer"],
        "image": img,
        "sources": res["sources"],
        "debug": {
            "top_score": round(res["top_score"], 3),
            "grounded": res["grounded"],
            "hybrid": C.ENABLE_HYBRID,
            "search_query": res["search_query"],
            "image_source": "pdf" if topic_imgs is not None else "fallback",
        },
    }


@app.get("/topic-image/{topic_id}/{filename}")
def get_topic_image(topic_id: str, filename: str):
    try:
        base_dir = os.path.join(store.tdir(topic_id), "images")
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid topicId.")
    safe_name = os.path.basename(filename)
    if safe_name != filename or not safe_name.lower().endswith(".png"):
        raise HTTPException(status_code=400, detail="Invalid image filename.")
    path = os.path.join(base_dir, safe_name)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Image not found.")
    return FileResponse(path, media_type="image/png")


@app.get("/images/{topic_id}")
def list_images(topic_id: str):
    try:
        loaded = store.load(topic_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid topicId.")
    if loaded is None:
        raise HTTPException(status_code=404, detail="Unknown topicId.")
    topic_imgs = store.load_images(topic_id)
    if topic_imgs is not None:
        img_items, _ = topic_imgs
        return [{**it, "url": f"/topic-image/{topic_id}/{it['filename']}"} for it in img_items]
    return [{**it, "url": f"/static/images/{it['filename']}"} for it in IMAGES]
