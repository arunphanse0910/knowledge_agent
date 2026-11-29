"""
Vector storage (Module 5, "Store the vectors in..."). FAISS is used by
default - the blueprint's own guidance is "FAISS for a simpler academic
prototype" vs. Qdrant "if you want a more production-style vector
database with metadata filtering". For a laptop-run student project with
a few hundred chunks, a server process buys nothing, so FAISS is the
default here. VectorStore is written as a small, swappable interface
(add / search / save / load / delete) specifically so a QdrantVectorStore
implementing the same four methods is a drop-in replacement later -
see README "Swapping FAISS for Qdrant".

We use IndexIDMap2(IndexFlatIP) so FAISS's internal ids ARE our
DocumentChunk primary keys - no separate id-mapping file to keep in sync,
and deletions (re-processing a document) are a single remove_ids call.
"""
from __future__ import annotations

import os
import threading
from typing import List, Sequence, Tuple

import faiss
import numpy as np
from django.conf import settings

_store = None
_store_lock = threading.Lock()


class VectorStore:
    def __init__(self, dimension: int, index_path: str | None = None):
        self.dimension = dimension
        self.index_path = index_path or os.path.join(settings.MEDIA_ROOT, "vector_index", "index.faiss")
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        self.index = self._load_or_create()
        self._lock = threading.Lock()

    def _load_or_create(self):
        if os.path.exists(self.index_path):
            return faiss.read_index(self.index_path)
        base = faiss.IndexFlatIP(self.dimension)
        return faiss.IndexIDMap2(base)

    def add(self, ids: Sequence[int], vectors: np.ndarray) -> None:
        if len(ids) == 0:
            return
        with self._lock:
            id_array = np.asarray(ids, dtype="int64")
            # Remove any existing rows for these ids first (re-processing
            # a document must overwrite, not duplicate, its vectors).
            self.index.remove_ids(id_array)
            self.index.add_with_ids(vectors.astype("float32"), id_array)
            self.save()

    def remove(self, ids: Sequence[int]) -> None:
        if len(ids) == 0:
            return
        with self._lock:
            self.index.remove_ids(np.asarray(ids, dtype="int64"))
            self.save()

    def search(self, query_vector: np.ndarray, k: int = 20,
               allowed_ids: Sequence[int] | None = None) -> List[Tuple[int, float]]:
        """Returns [(chunk_id, similarity_score), ...] sorted best-first.

        If allowed_ids is given, we over-fetch and filter rather than use
        FAISS's IDSelector pre-filter, which keeps this correct across
        FAISS versions/index types with no extra dependency - fine at the
        scale of a student project's document set.
        """
        if self.index.ntotal == 0:
            return []
        query = np.asarray(query_vector, dtype="float32").reshape(1, -1)
        fetch_k = k if allowed_ids is None else min(self.index.ntotal, max(k * 5, k + 50))
        scores, ids = self.index.search(query, fetch_k)
        results = []
        allowed_set = set(allowed_ids) if allowed_ids is not None else None
        for score, idx in zip(scores[0], ids[0]):
            if idx == -1:
                continue
            if allowed_set is not None and idx not in allowed_set:
                continue
            results.append((int(idx), float(score)))
            if len(results) >= k:
                break
        return results

    def save(self) -> None:
        faiss.write_index(self.index, self.index_path)

    @property
    def size(self) -> int:
        return self.index.ntotal


def get_vector_store() -> VectorStore:
    global _store
    if _store is None:
        with _store_lock:
            if _store is None:
                from rag_core.embeddings import embedding_dimension
                _store = VectorStore(dimension=embedding_dimension())
    return _store


def reset_vector_store_singleton():
    """Used by tests / management commands that rebuild the index from
    scratch and need the in-process singleton to pick up the fresh file."""
    global _store
    with _store_lock:
        _store = None
