"""FastAPI front desk: validates input, calls the pipeline, returns JSON or clear error codes."""
import hashlib
import os
import tempfile

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from . import chunker, config as C, extract, images, llm, rag, store

app = FastAPI(title="AI Tutor", description="RAG tutor over a chapter PDF, with diagram retrieval.")
app.mount("/static", StaticFiles(directory="static"), name="static")

IMAGES = images.load_images()
IMG_VECS = None  # built lazily on first use so the server starts even if Ollama is slow


def _img_vecs():
    global IMG_VECS
    if IMG_VECS is None:
        IMG_VECS = images.build_image_index(IMAGES)
    return IMG_VECS


def _load_topic(topic_id: str):
    try:
        t = store.load(topic_id)
    except ValueError:
        raise HTTPException(400, "Invalid topicId")
    if t is None:
        raise HTTPException(404, "Unknown topicId - upload a PDF first")
    return t


@app.get("/")
def home():
    return FileResponse("static/index.html")


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Only .pdf files are accepted")
    data = await file.read(C.MAX_PDF_MB * 1024 * 1024 + 1)
    if len(data) > C.MAX_PDF_MB * 1024 * 1024:
        raise HTTPException(413, f"PDF larger than {C.MAX_PDF_MB} MB")
    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "File is not a real PDF")

    # Same PDF uploaded twice -> same topicId (dedupe by content hash, skip re-embedding)
    topic_id = hashlib.sha256(data).hexdigest()[:12]
    existing = store.load(topic_id)
    if existing is not None:
        meta_pages = len({p for c in existing[0] for p in c["pages"]})
        return {"topicId": topic_id, "pages": meta_pages, "chunks": len(existing[0]), "cached": True}

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as t:
        t.write(data)
        path = t.name
    try:
        pages = extract.extract_pages(path)
    except ValueError as e:
        raise HTTPException(422, str(e))
    finally:
        os.unlink(path)

    chunks = chunker.chunk_pages(pages)
    if not chunks:
        raise HTTPException(422, "No usable text found")
    try:
        vecs = np.vstack(
            [
                llm.embed(["search_document: " + c["text"] for c in chunks[i : i + 16]])
                for i in range(0, len(chunks), 16)  # batch to stay inside model limits
            ]
        )
    except llm.ModelUnavailable as e:
        raise HTTPException(503, f"{e}. Is Ollama running?")

    store.save(topic_id, chunks, vecs, {"filename": file.filename, "pages": len(pages)})
    return {"topicId": topic_id, "pages": len(pages), "chunks": len(chunks), "cached": False}


class ChatIn(BaseModel):
    topicId: str
    question: str = Field(min_length=2, max_length=500)

    @field_validator("question")
    @classmethod
    def not_blank(cls, v: str) -> str:
        v = v.strip()
        if len(v) < 2:
            raise ValueError("Question is empty")
        return v


@app.post("/chat")
def chat(body: ChatIn):
    chunks, vecs = _load_topic(body.topicId)
    try:
        diagram = images.match_diagram(body.question, IMAGES, _img_vecs())
        res = rag.answer(body.question, chunks, vecs, diagram)
        img = images.pick_image(body.question, res["answer"], IMAGES, _img_vecs(), grounded=res["grounded"])
    except llm.ModelUnavailable as e:
        raise HTTPException(503, f"{e}. Is Ollama running?")
    return {
        "answer": res["answer"],
        "image": img,
        "sources": res["sources"],
        "grounded": res["grounded"],
        "debug": {"top_score": round(res["top_score"], 3)},
    }


@app.get("/images/{topic_id}")
def list_images(topic_id: str):
    _load_topic(topic_id)
    return [{**i, "url": f"/static/images/{i['filename']}"} for i in IMAGES]
