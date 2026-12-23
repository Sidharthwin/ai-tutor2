"""Shared helper: build chunks + vectors for a PDF without running the server."""
import numpy as np

from app import chunker, extract, llm


def index_pdf(pdf_path, target_words=None, overlap_words=None):
    pages = extract.extract_pages(pdf_path)
    chunks = chunker.chunk_pages(pages, target_words, overlap_words)
    vecs = np.vstack(
        [
            llm.embed(["search_document: " + c["text"] for c in chunks[i : i + 16]])
            for i in range(0, len(chunks), 16)
        ]
    )
    return chunks, vecs
