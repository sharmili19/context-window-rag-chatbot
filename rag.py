"""Hybrid RAG: documents and websites in one ChromaDB store, scoped per chat.

Ollama provides local embeddings (unchanged from the original project). Every chunk
carries chat_id, source_type ("document" | "website"), source, page and section
metadata, so retrieval never mixes sources between chats and citations are real.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Callable, Dict, List, Optional, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import chromadb

from config import load_env_config

from loaders import Chunk, Segment, chunk_segments

load_env_config()  # make .env values (OLLAMA_*, CHROMA_PATH) visible before reading them

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
CHROMA_PATH = os.getenv("CHROMA_PATH", "chroma_db")
COLLECTION_NAME = "knowledge_base"
EMBED_BATCH_SIZE = 32
DOCUMENT = "document"
WEBSITE = "website"

EmbedFn = Callable[[List[str]], List[List[float]]]


class EmbeddingError(RuntimeError):
    """Raised when the embedding service cannot be used."""


def _ollama_embeddings(texts: List[str]) -> List[List[float]]:
    """Create embeddings through Ollama's local /api/embed endpoint."""
    if not texts:
        return []
    request = Request(
        f"{OLLAMA_HOST}/api/embed",
        data=json.dumps({"model": EMBEDDING_MODEL, "input": texts}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=300) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        details = exc.read().decode("utf-8", errors="replace")
        if exc.code == 404:
            raise EmbeddingError(
                f"Ollama could not find embedding model '{EMBEDDING_MODEL}'. Run: ollama pull {EMBEDDING_MODEL}"
            ) from exc
        raise EmbeddingError(f"Ollama embedding API returned HTTP {exc.code}: {details[:300]}") from exc
    except URLError as exc:
        raise EmbeddingError(
            f"Cannot connect to Ollama at {OLLAMA_HOST}. Start the Ollama application first."
        ) from exc
    except TimeoutError as exc:
        raise EmbeddingError("Ollama embedding request timed out. Try a smaller source.") from exc
    except json.JSONDecodeError as exc:
        raise EmbeddingError("Ollama returned an invalid embedding response.") from exc
    embeddings = result.get("embeddings")
    if not isinstance(embeddings, list) or len(embeddings) != len(texts):
        raise EmbeddingError("Ollama returned an unexpected number of embeddings.")
    return embeddings


def make_source_key(source_type: str, name: str, content_hash: str) -> str:
    return hashlib.sha256(f"{source_type}|{name}|{content_hash}".encode("utf-8")).hexdigest()[:24]


class KnowledgeBase:
    """Persistent vector store with per-chat source isolation."""

    def __init__(self, path: Optional[str] = None, embed_fn: Optional[EmbedFn] = None) -> None:
        self.client = chromadb.PersistentClient(path=path or CHROMA_PATH)
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
        )
        self._embed: EmbedFn = embed_fn or _ollama_embeddings

    # ------------------------------------------------------------------ ingest
    def has_source(self, chat_id: str, source_key: str) -> bool:
        found = self.collection.get(
            where={"$and": [{"chat_id": chat_id}, {"source_key": source_key}]}, limit=1, include=[]
        )
        return bool(found.get("ids"))

    def add_source(
        self,
        chat_id: str,
        source_type: str,
        name: str,
        content_hash: str,
        segments: Sequence[Segment],
        url: str = "",
        progress: Optional[Callable[[float], None]] = None,
    ) -> Dict[str, Any]:
        """Chunk, embed and store a source. Returns {"status": "indexed"|"duplicate", ...}."""
        source_key = make_source_key(source_type, name, content_hash)
        if self.has_source(chat_id, source_key):
            return {"status": "duplicate", "source_key": source_key, "chunks": 0}

        chunks: List[Chunk] = chunk_segments(list(segments))
        if not chunks:
            raise ValueError(f"No readable text was found in {name}.")

        stored = 0
        try:
            for start in range(0, len(chunks), EMBED_BATCH_SIZE):
                batch = chunks[start : start + EMBED_BATCH_SIZE]
                embeddings = self._embed([c.text for c in batch])
                self.collection.upsert(
                    ids=[f"{chat_id}_{source_key}_{start + i}" for i in range(len(batch))],
                    embeddings=embeddings,
                    documents=[c.text for c in batch],
                    metadatas=[
                        {
                            "chat_id": chat_id,
                            "source_type": source_type,
                            "source": name,
                            "source_key": source_key,
                            "url": url,
                            "page": c.page if c.page is not None else -1,
                            "section": c.section or "",
                            "chunk_index": start + i,
                        }
                        for i, c in enumerate(batch)
                    ],
                )
                stored += len(batch)
                if progress:
                    progress(stored / len(chunks))
        except Exception:
            # Never leave a half-indexed source behind; a retry must start clean.
            self.delete_source(chat_id, source_key)
            raise
        return {"status": "indexed", "source_key": source_key, "chunks": stored}

    # ------------------------------------------------------------------ query
    def search(
        self,
        question: str,
        chat_id: str,
        source_types: Optional[Sequence[str]] = None,
        top_k: int = 4,
        max_distance: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Semantic search inside one chat. With several source types, each gets its own quota."""
        types = list(source_types) if source_types else [DOCUMENT, WEBSITE]
        query_embedding = self._embed([question])[0]
        per_type = top_k if len(types) == 1 else max(2, (top_k + 1) // 2)
        hits: List[Dict[str, Any]] = []
        for source_type in types:
            where = {"$and": [{"chat_id": chat_id}, {"source_type": source_type}]}
            available = self.collection.get(where=where, include=[])
            total = len(available.get("ids", []))
            if total == 0:
                continue
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=min(per_type, total),
                where=where,
                include=["documents", "metadatas", "distances"],
            )
            for text, meta, distance in zip(
                results["documents"][0], results["metadatas"][0], results["distances"][0]
            ):
                if max_distance is not None and distance > max_distance:
                    continue
                page = meta.get("page", -1)
                hits.append(
                    {
                        "text": text,
                        "source": meta.get("source", "Unknown"),
                        "source_type": meta.get("source_type", source_type),
                        "url": meta.get("url", ""),
                        "page": page if isinstance(page, int) and page >= 0 else None,
                        "section": meta.get("section", ""),
                        "chunk_index": meta.get("chunk_index", 0),
                        "distance": float(distance),
                    }
                )
        hits.sort(key=lambda h: h["distance"])
        return hits

    def _hit_from(self, text: str, meta: Dict[str, Any], distance: float = 0.0) -> Dict[str, Any]:
        page = meta.get("page", -1)
        return {
            "text": text,
            "source": meta.get("source", "Unknown"),
            "source_type": meta.get("source_type", DOCUMENT),
            "url": meta.get("url", ""),
            "page": page if isinstance(page, int) and page >= 0 else None,
            "section": meta.get("section", ""),
            "chunk_index": meta.get("chunk_index", 0),
            "distance": float(distance),
        }

    def get_by_page(self, chat_id: str, page: int, source_types: Optional[Sequence[str]] = None,
                    limit: int = 6) -> List[Dict[str, Any]]:
        """Return chunks that belong to an exact page/slide number (for 'explain page 5')."""
        where: Dict[str, Any] = {"$and": [{"chat_id": chat_id}, {"page": page}]}
        records = self.collection.get(where=where, include=["documents", "metadatas"])
        hits = [self._hit_from(t, m) for t, m in zip(records.get("documents") or [], records.get("metadatas") or [])
                if not source_types or m.get("source_type") in source_types]
        hits.sort(key=lambda h: (h["source"], h["chunk_index"]))
        return hits[:limit]

    def sample_chunks(self, chat_id: str, source_types: Optional[Sequence[str]] = None,
                      limit: int = 10) -> List[Dict[str, Any]]:
        """Evenly spaced chunks across each source, in reading order (for whole-source summaries)."""
        records = self.collection.get(where={"chat_id": chat_id}, include=["documents", "metadatas"])
        by_source: Dict[str, List[Dict[str, Any]]] = {}
        for text, meta in zip(records.get("documents") or [], records.get("metadatas") or []):
            if source_types and meta.get("source_type") not in source_types:
                continue
            by_source.setdefault(meta["source_key"], []).append(self._hit_from(text, meta))
        if not by_source:
            return []
        quota = max(2, limit // len(by_source))
        picked: List[Dict[str, Any]] = []
        for hits in by_source.values():
            hits.sort(key=lambda h: h["chunk_index"])
            if len(hits) <= quota:
                picked.extend(hits)
            else:
                step = (len(hits) - 1) / (quota - 1)
                picked.extend(hits[round(i * step)] for i in range(quota))
        return picked

    # ------------------------------------------------------------------ manage
    def list_sources(self, chat_id: str) -> List[Dict[str, Any]]:
        records = self.collection.get(where={"chat_id": chat_id}, include=["metadatas"])
        sources: Dict[str, Dict[str, Any]] = {}
        for meta in records.get("metadatas") or []:
            key = meta["source_key"]
            entry = sources.setdefault(
                key,
                {"source_key": key, "name": meta["source"], "source_type": meta["source_type"],
                 "url": meta.get("url", ""), "chunks": 0},
            )
            entry["chunks"] += 1
        return sorted(sources.values(), key=lambda s: (s["source_type"], s["name"].casefold()))

    def delete_source(self, chat_id: str, source_key: str) -> None:
        self.collection.delete(where={"$and": [{"chat_id": chat_id}, {"source_key": source_key}]})

    def delete_chat(self, chat_id: str) -> None:
        self.collection.delete(where={"chat_id": chat_id})

    def count(self, chat_id: Optional[str] = None) -> int:
        if chat_id is None:
            return self.collection.count()
        return len(self.collection.get(where={"chat_id": chat_id}, include=[]).get("ids", []))


# Backwards-compatible name used by the original app.
DocumentRAG = KnowledgeBase


def format_location(hit: Dict[str, Any]) -> str:
    """Human-readable location such as 'report.pdf, p. 12' or 'example.com, section: Intro'."""
    parts = [hit["source"]]
    if hit.get("page") is not None:
        label = "slide" if str(hit.get("section", "")).lower().startswith("slide") else "p."
        parts.append(f"{label} {hit['page']}")
    elif hit.get("section"):
        parts.append(f"section: {hit['section']}")
    return ", ".join(parts)
