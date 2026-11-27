"""Lightweight persistent NumPy vector store with cosine similarity search."""

from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np

from .document_loader import Chunk


@dataclass
class StoredChunk:
    """Chunk metadata persisted alongside its embedding row."""

    doc_id: str
    filename: str
    chunk_index: int
    text: str


@dataclass
class SearchResult:
    """Retrieved chunk and its cosine similarity score."""

    doc_id: str
    filename: str
    chunk_index: int
    text: str
    score: float


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (matrix / norms).astype(np.float32)


class VectorStore:
    """Thread-safe local vector store backed by JSON metadata and an NPY matrix."""

    def __init__(self, data_dir: Path) -> None:
        self._lock = threading.Lock()
        self._data_dir = Path(data_dir)
        self._data_dir.mkdir(parents=True, exist_ok=True)
        self._meta_path = self._data_dir / "metadata.json"
        self._vec_path = self._data_dir / "embeddings.npy"

        self._chunks: list[StoredChunk] = []
        self._documents: dict[str, dict] = {}
        self._embeddings: np.ndarray | None = None
        self._embedding_model: str | None = None
        self._load()

    def _load(self) -> None:
        if not self._meta_path.exists():
            return
        raw = json.loads(self._meta_path.read_text(encoding="utf-8"))
        self._chunks = [StoredChunk(**item) for item in raw.get("chunks", [])]
        self._documents = raw.get("documents", {})
        self._embedding_model = raw.get("embedding_model")

        if self._vec_path.exists() and self._chunks:
            arr = np.load(self._vec_path)
            if len(arr) == len(self._chunks):
                self._embeddings = arr.astype(np.float32)
            else:
                self._chunks = []
                self._documents = {}
                self._embeddings = None

    def _save(self) -> None:
        payload = {
            "embedding_model": self._embedding_model,
            "documents": self._documents,
            "chunks": [asdict(c) for c in self._chunks],
        }
        self._meta_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        if self._embeddings is not None and len(self._chunks) > 0:
            np.save(self._vec_path, self._embeddings)
        elif self._vec_path.exists():
            self._vec_path.unlink()

    def add_document(
        self,
        doc_id: str,
        filename: str,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
        embedding_model: str,
    ) -> dict:
        """Add chunks and normalized embeddings for a single document."""
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings.")
        if not chunks:
            raise ValueError("Cannot add a document with zero chunks.")

        mat = _normalize_rows(np.asarray(embeddings, dtype=np.float32))

        with self._lock:
            if self._embeddings is not None:
                if self._embeddings.shape[1] != mat.shape[1]:
                    raise ValueError(
                        f"Embedding dimension mismatch ({mat.shape[1]} vs existing {self._embeddings.shape[1]}). "
                        "Clear the knowledge base before switching embedding models."
                    )
                self._embeddings = np.vstack([self._embeddings, mat])
            else:
                self._embeddings = mat

            self._embedding_model = embedding_model
            for ch in chunks:
                self._chunks.append(
                    StoredChunk(
                        doc_id=ch.doc_id,
                        filename=ch.filename,
                        chunk_index=ch.chunk_index,
                        text=ch.text,
                    )
                )

            doc_info = {
                "doc_id": doc_id,
                "filename": filename,
                "chunk_count": len(chunks),
                "char_count": sum(len(c.text) for c in chunks),
                "embedding_model": embedding_model,
                "added_at": datetime.now(timezone.utc).isoformat(),
            }
            self._documents[doc_id] = doc_info
            self._save()
            return doc_info

    def search(self, query_embedding: Sequence[float], top_k: int = 5) -> list[SearchResult]:
        """Return top-k chunks ranked by cosine similarity."""
        with self._lock:
            if self._embeddings is None or not self._chunks:
                return []

            q = np.asarray(query_embedding, dtype=np.float32)
            norm = float(np.linalg.norm(q))
            if norm == 0.0:
                return []
            q = q / norm

            if q.shape[0] != self._embeddings.shape[1]:
                raise ValueError(
                    f"Query embedding dimension ({q.shape[0]}) does not match indexed dimension "
                    f"({self._embeddings.shape[1]}). Ensure the same embedding model is selected."
                )

            scores = self._embeddings @ q
            k = min(max(top_k, 1), len(self._chunks))
            top_indices = np.argsort(scores)[::-1][:k]

            results: list[SearchResult] = []
            for idx in top_indices:
                chunk = self._chunks[int(idx)]
                results.append(
                    SearchResult(
                        doc_id=chunk.doc_id,
                        filename=chunk.filename,
                        chunk_index=chunk.chunk_index,
                        text=chunk.text,
                        score=float(scores[int(idx)]),
                    )
                )
            return results

    def list_documents(self) -> list[dict]:
        """Return metadata for all indexed documents, newest first."""
        with self._lock:
            docs = list(self._documents.values())
            docs.sort(key=lambda d: d.get("added_at", ""), reverse=True)
            return docs

    def delete_document(self, doc_id: str) -> bool:
        """Remove a document and all its chunk vectors from the store."""
        with self._lock:
            if doc_id not in self._documents:
                return False

            keep_indices = [i for i, c in enumerate(self._chunks) if c.doc_id != doc_id]
            self._chunks = [self._chunks[i] for i in keep_indices]
            del self._documents[doc_id]

            if keep_indices and self._embeddings is not None:
                self._embeddings = self._embeddings[keep_indices]
            else:
                self._embeddings = None
                self._embedding_model = None

            self._save()
            return True

    def clear(self) -> None:
        """Remove all documents and embeddings."""
        with self._lock:
            self._chunks = []
            self._documents = {}
            self._embeddings = None
            self._embedding_model = None
            self._save()

    def stats(self) -> dict:
        """Return summary statistics for health/status endpoints."""
        with self._lock:
            return {
                "document_count": len(self._documents),
                "chunk_count": len(self._chunks),
                "embedding_model": self._embedding_model,
                "vector_dim": int(self._embeddings.shape[1]) if self._embeddings is not None else None,
            }
