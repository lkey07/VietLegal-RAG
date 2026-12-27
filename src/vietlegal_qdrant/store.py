"""BM25 and dense vectors in one Qdrant collection, fused with RRF on the server."""

from __future__ import annotations

import re
import unicodedata
import zlib
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from qdrant_client import QdrantClient, models

DENSE, SPARSE = "dense", "bm25"
BM25_K1, BM25_B = 1.2, 0.75  # the constants of SQLite FTS5
# Qdrant counts ranks from 0 and the submitted pipeline from 1, so 61 here equals k=60 there.
RRF_K = 61
_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


@dataclass(frozen=True)
class Passage:
    passage_id: str
    text: str


@dataclass(frozen=True)
class Hit:
    passage_id: str
    text: str
    score: float


def tokens(text: str) -> list[str]:
    """Lowercase words with their Vietnamese accents."""

    return _TOKEN.findall(unicodedata.normalize("NFC", text).casefold())


def _sparse(weights: dict[str, float]) -> models.SparseVector:
    merged: dict[int, float] = {}
    for token, weight in weights.items():
        index = zlib.crc32(token.encode())
        merged[index] = merged.get(index, 0.0) + weight
    return models.SparseVector(indices=list(merged), values=list(merged.values()))


def document_vector(text: str, average_length: float) -> models.SparseVector:
    """The term-frequency part of BM25; Qdrant multiplies it by the IDF when searching."""

    counts = Counter(tokens(text))
    norm = BM25_K1 * (1 - BM25_B + BM25_B * counts.total() / average_length)
    return _sparse({t: n * (BM25_K1 + 1) / (n + norm) for t, n in counts.items()})


def query_vector(text: str) -> models.SparseVector:
    return _sparse(dict.fromkeys(tokens(text), 1.0))


class LegalStore:
    def __init__(self, client: QdrantClient, collection: str) -> None:
        self._client = client
        self._collection = collection

    def build(
        self, passages: Sequence[Passage], vectors: Iterable[Any], *, dimensions: int, batch_size: int = 256
    ) -> None:
        """Create the collection. Raises when it already exists, so nothing is overwritten."""

        average_length = sum(len(tokens(p.text)) for p in passages) / len(passages)
        self._client.create_collection(
            self._collection,
            vectors_config={DENSE: models.VectorParams(size=dimensions, distance=models.Distance.COSINE)},
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        points = (
            models.PointStruct(
                id=index,
                vector={DENSE: list(map(float, vector)), SPARSE: document_vector(passage.text, average_length)},
                payload={"passage_id": passage.passage_id, "text": passage.text},
            )
            for index, (passage, vector) in enumerate(zip(passages, vectors, strict=True))
        )
        self._client.upload_points(self._collection, points, batch_size=batch_size, wait=True)

    def search_bm25(self, question: str, *, top_k: int) -> list[Hit]:
        return self._query(query=query_vector(question), using=SPARSE, limit=top_k)

    def search_dense(self, vector: Sequence[float], *, top_k: int) -> list[Hit]:
        return self._query(query=list(vector), using=DENSE, limit=top_k)

    def search_hybrid(
        self, question: str, vector: Sequence[float], *, branch_top_k: int = 40, top_k: int = 20
    ) -> list[Hit]:
        """Fuse the best passages of both branches with equal weights, in one request."""

        return self._query(
            prefetch=[
                models.Prefetch(query=query_vector(question), using=SPARSE, limit=branch_top_k),
                models.Prefetch(query=list(vector), using=DENSE, limit=branch_top_k),
            ],
            query=models.RrfQuery(rrf=models.Rrf(k=RRF_K)),
            limit=top_k,
        )

    def _query(self, **request: Any) -> list[Hit]:
        points = self._client.query_points(self._collection, with_payload=True, **request).points
        return [Hit(p.payload["passage_id"], p.payload["text"], p.score) for p in points]
