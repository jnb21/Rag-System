"""Level 3: turn text into vectors, on this machine."""

from functools import lru_cache

import numpy as np

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def _model():
    # Imported here because it pulls in torch, which is slow to load.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME)


def embed(texts):
    """Return one row per text. Texts with similar meanings get similar rows.

    Rows are normalized to length 1, so a dot product between two of them is
    their cosine similarity.
    """
    vectors = _model().encode(list(texts), normalize_embeddings=True)
    return np.asarray(vectors, dtype=np.float32)
