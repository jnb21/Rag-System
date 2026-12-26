"""Level 4: keep chunks with their vectors, and find the closest ones."""

import json
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np

from level2_chunk.chunker import Chunk


class VectorStore:
    """Row i of `vectors` belongs to `chunks[i]`. Vectors must have length 1."""

    def __init__(self, chunks, vectors):
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        self.chunks = list(chunks)
        self.vectors = vectors

    def search(self, query_vector, top_k=3):
        """Return the top_k (chunk, score) pairs, best first.

        This compares the question with every chunk. That is exact and fast
        for thousands of chunks; vector databases exist for millions.
        """
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        if not self.chunks:
            return []
        scores = self.vectors @ query_vector
        best = np.argsort(-scores)[:top_k]
        return [(self.chunks[i], float(scores[i])) for i in best]

    def save(self, path):
        """Write chunks and vectors to one .npz file, replacing any previous one."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        chunks_json = json.dumps([asdict(chunk) for chunk in self.chunks])
        # Write to the side, then swap: an interrupted save can't damage the old index.
        temporary = path.with_name(path.name + ".tmp")
        with open(temporary, "wb") as file:
            np.savez(file, vectors=self.vectors, chunks=np.array(chunks_json))
        os.replace(temporary, path)

    @classmethod
    def load(cls, path):
        # allow_pickle=False: opening an index file can never run code.
        with np.load(path, allow_pickle=False) as data:
            chunks = [Chunk(**fields) for fields in json.loads(data["chunks"].item())]
            return cls(chunks, data["vectors"])
