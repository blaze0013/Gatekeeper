"""One shared CPU MiniLM model; one normalized vector per submitted message."""

from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np

from gateway import config

_MODEL_LOCK = Lock()


def unit_vector(value: Any) -> np.ndarray:
    """Validate dimensions and finite values, then normalize a copied vector."""
    vector = np.asarray(value, dtype=np.float32)
    if vector.shape != (config.EMBEDDING_DIM,) or not np.isfinite(vector).all():
        raise ValueError("invalid embedding")
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("invalid embedding norm")
    return vector / norm


@lru_cache(maxsize=1)
def _load_model() -> Any:
    """Called under the model lock so concurrent first requests load only once."""
    from sentence_transformers import SentenceTransformer

    settings = {"device": "cpu", "cache_folder": str(Path(__file__).resolve().parents[1] / ".cache" / "models")}
    try:
        return SentenceTransformer(config.EMBEDDING_MODEL, local_files_only=True, **settings)
    except OSError:
        return SentenceTransformer(config.EMBEDDING_MODEL, **settings)


class Embedder:
    """Encode once; callers reuse the returned vector for memory and later risk tracking."""

    def __call__(self, text: str) -> np.ndarray:
        with _MODEL_LOCK:
            vector = _load_model().encode(text, normalize_embeddings=True, convert_to_numpy=True,
                                          show_progress_bar=False)
        return unit_vector(vector)
