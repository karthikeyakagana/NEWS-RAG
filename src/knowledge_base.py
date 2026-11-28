"""Static background knowledge base: chunking, indexing into Chroma, and search.

Chunking note: an earlier fixed-size chunker greedily merged short paragraphs,
so e.g. the "ceasefire" definition ended up in the same chunk as "quantitative
easing". The background files are list-like (one concept per paragraph), so
each paragraph is now an atomic chunk; only unusually long paragraphs are split
by size.
"""

import re
from pathlib import Path

from src import config


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #
def _split_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def _split_long_paragraph(paragraph: str, max_chars: int) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", paragraph)
    pieces, current = [], ""
    for sentence in sentences:
        if current and len(current) + 1 + len(sentence) > max_chars:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def chunk_text(text: str, max_chars: int = config.MAX_CHUNK_CHARS) -> list[str]:
    """Paragraph-based chunking: one paragraph = one chunk, size-split only if too long."""
    chunks: list[str] = []
    for paragraph in _split_paragraphs(text):
        if len(paragraph) <= max_chars:
            chunks.append(paragraph)
        else:
            chunks.extend(_split_long_paragraph(paragraph, max_chars))
    return chunks


def naive_chunk_text(text: str, chunk_size: int = 1000) -> list[str]:
    """The original fixed-size chunker (kept only for before/after comparison).

    Greedily packs paragraphs into a chunk until chunk_size is reached,
    regardless of whether they are topically related.
    """
    chunks, current = [], ""
    for paragraph in _split_paragraphs(text):
        if current and len(current) + 2 + len(paragraph) > chunk_size:
            chunks.append(current)
            current = paragraph
        else:
            current = f"{current}\n\n{paragraph}".strip()
    if current:
        chunks.append(current)
    return chunks


def load_documents(docs_dir: Path = config.BACKGROUND_DOCS_DIR) -> dict[str, str]:
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(docs_dir.glob("*.txt"))}


# --------------------------------------------------------------------------- #
# Chroma vector store (imports are lazy so chunking works without chromadb)
# --------------------------------------------------------------------------- #
def _embedding_function():
    from chromadb.utils import embedding_functions

    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=config.EMBEDDING_MODEL
    )


def _client():
    import chromadb

    return chromadb.PersistentClient(path=str(config.CHROMA_DIR))


def build_index() -> dict[str, int]:
    """(Re)build the Chroma collection from data/background/*.txt.

    Returns the number of chunks produced per source file.
    """
    client = _client()
    try:
        client.delete_collection(config.CHROMA_COLLECTION)
    except Exception:
        pass
    collection = client.create_collection(
        name=config.CHROMA_COLLECTION, embedding_function=_embedding_function()
    )

    ids, documents, metadatas, counts = [], [], [], {}
    for filename, text in load_documents().items():
        chunks = chunk_text(text)
        counts[filename] = len(chunks)
        for i, chunk in enumerate(chunks):
            ids.append(f"{filename}::{i}")
            documents.append(chunk)
            metadatas.append({"source": filename, "chunk_index": i})

    if documents:
        collection.add(ids=ids, documents=documents, metadatas=metadatas)
    return counts


def get_collection():
    return _client().get_or_create_collection(
        name=config.CHROMA_COLLECTION, embedding_function=_embedding_function()
    )


def search(query: str, k: int = config.TOP_K_BACKGROUND) -> list[dict]:
    collection = get_collection()
    if collection.count() == 0:
        build_index()
        collection = get_collection()

    result = collection.query(query_texts=[query], n_results=min(k, collection.count()))
    return [
        {"content": doc, "source": meta["source"], "distance": dist}
        for doc, meta, dist in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        )
    ]
