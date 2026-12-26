"""The indexed records, loaded once and usable without an API key."""

from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import faiss
import numpy as np

from src.indexing import load_knowledge_base
from src.patients import PatientDirectory


@dataclass
class KnowledgeBase:
    """The FAISS index, its metadata and a copy of its vectors for direct scoring."""

    index: faiss.Index
    metadata: list[dict]
    vectors: np.ndarray = field(repr=False)
    _positions: dict[str, int] = field(repr=False)

    @classmethod
    def load(cls, index_path: str | Path, metadata_path: str | Path) -> "KnowledgeBase":
        index, metadata = load_knowledge_base(index_path, metadata_path)
        vectors = index.reconstruct_n(0, index.ntotal)
        positions = {doc["filename"].lower(): i for i, doc in enumerate(metadata)}
        return cls(index, metadata, vectors, positions)

    def __len__(self) -> int:
        return len(self.metadata)

    @property
    def dimensions(self) -> int:
        return self.index.d

    @cached_property
    def patients(self) -> PatientDirectory:
        return PatientDirectory(self.metadata)

    @property
    def unit_length(self) -> bool:
        """True when every stored vector has length 1."""
        return bool(np.allclose(np.linalg.norm(self.vectors, axis=1), 1.0, atol=1e-3))

    def position_of(self, filename: str) -> int | None:
        """Return the record's position, ignoring case, or None."""
        return self._positions.get(filename.lower())

    def similarities(self, query: np.ndarray, positions: list[int] | None = None) -> np.ndarray:
        """Cosine similarity between the query and each record (all, or the given positions)."""
        vectors = self.vectors if positions is None else self.vectors[positions]
        norms = np.linalg.norm(vectors, axis=1) * np.linalg.norm(query)
        return (vectors @ query) / np.where(norms == 0, 1, norms)

    def search(self, query: np.ndarray, k: int) -> list[tuple[int, float]]:
        """Return the k nearest records as (position, cosine similarity), closest first.

        The order comes from FAISS. The scores are added for display only.
        """
        _, indices = self.index.search(query.reshape(1, -1).astype("float32"), k)
        # FAISS fills missing results with -1, which Python would read as "last record".
        positions = [int(i) for i in indices[0] if i >= 0]
        scores = self.similarities(query, positions)
        return list(zip(positions, scores.tolist()))

    def neighbours(self, position: int, k: int = 5) -> list[tuple[int, float]]:
        """Return the k records most similar to a stored record, without the record itself."""
        scores = self.similarities(self.vectors[position])
        order = [int(i) for i in np.argsort(-scores, kind="stable") if i != position]
        return [(i, float(scores[i])) for i in order[:k]]
