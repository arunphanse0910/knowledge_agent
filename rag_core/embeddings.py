"""
Module 5 - Embedding Generation.

Wraps a sentence-transformers bi-encoder. The model is loaded lazily and
cached as a process-level singleton, since loading it is the slowest part
of a cold start and every request needs the same model.

NOTE ON FIRST RUN: the model weights are pulled from the Hugging Face Hub
the first time this runs, which needs outbound internet access. After
that they're cached under ~/.cache/huggingface. If you're deploying
somewhere offline, pre-download the model and set
SENTENCE_TRANSFORMERS_HOME, or swap EMBEDDING_MODEL_NAME for a locally
staged path.
"""
from __future__ import annotations

import threading
from typing import List

import numpy as np
from django.conf import settings

_model = None
_model_lock = threading.Lock()


def get_embedding_model():
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                from sentence_transformers import SentenceTransformer
                model_name = getattr(settings, "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
                _model = SentenceTransformer(model_name)
    return _model


def embed_texts(texts: List[str]) -> np.ndarray:
    """Returns an (N, D) float32 array, L2-normalised so that a dot
    product is equivalent to cosine similarity (this matters: vector_store
    uses IndexFlatIP, which is a plain inner product index)."""
    if not texts:
        return np.zeros((0, embedding_dimension()), dtype="float32")
    model = get_embedding_model()
    vectors = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vectors.astype("float32")


def embed_query(text: str) -> np.ndarray:
    return embed_texts([text])[0]


def embedding_dimension() -> int:
    dim = getattr(settings, "EMBEDDING_DIMENSION", None)
    if dim:
        return dim
    return get_embedding_model().get_sentence_embedding_dimension()
