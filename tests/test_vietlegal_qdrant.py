"""Checks of the Qdrant store that need neither a server nor a model."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytest.importorskip("qdrant_client")
from qdrant_client import QdrantClient  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uit_dsc_fixed_rag.e02_compare import weighted_rrf  # noqa: E402
from vietlegal_qdrant.store import LegalStore, Passage, tokens  # noqa: E402

PASSAGES = [
    Passage("a", "Người lao động được nghỉ phép năm mười hai ngày."),
    Passage("b", "Người điều khiển xe máy phải đội mũ bảo hiểm."),
    Passage("c", "Doanh nghiệp nộp thuế thu nhập doanh nghiệp theo quý."),
    Passage("d", "Mũ bảo hiểm phải đạt quy chuẩn kỹ thuật quốc gia về mũ."),
]
VECTORS = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0.8, 0.6]]


@pytest.fixture
def store() -> LegalStore:
    result = LegalStore(QdrantClient(":memory:"), "laws")
    result.build(PASSAGES, VECTORS, dimensions=3)
    return result


def test_words_keep_their_accents_in_both_unicode_forms() -> None:
    assert tokens("Mũ bảo_hiểm") == ["mũ", "bảo", "hiểm"]
    assert tokens("mu\u0303") == tokens("mũ") != tokens("mu")


def test_bm25_finds_only_passages_with_a_word_of_the_question(store: LegalStore) -> None:
    hits = store.search_bm25("thuế doanh nghiệp", top_k=4)
    assert [hit.passage_id for hit in hits] == ["c"]
    assert hits[0].text == PASSAGES[2].text


def test_hybrid_ranks_like_the_rrf_of_the_submitted_pipeline(store: LegalStore) -> None:
    question, vector = "đội mũ bảo hiểm khi đi xe", [0.1, 0.7, 0.7]
    branches = {
        "bm25": [h.passage_id for h in store.search_bm25(question, top_k=3)],
        "dense": [h.passage_id for h in store.search_dense(vector, top_k=3)],
    }
    expected = weighted_rrf(branches, weights={"bm25": 0.5, "dense": 0.5}, constant=60, top_k=4)
    hits = store.search_hybrid(question, vector, branch_top_k=3, top_k=4)
    assert {h.passage_id: pytest.approx(h.score / 2) for h in hits} == {
        row["chunk_id"]: row["rrf_score"] for row in expected
    }


def test_an_existing_collection_is_not_overwritten(store: LegalStore) -> None:
    with pytest.raises(ValueError):
        store.build(PASSAGES, VECTORS, dimensions=3)
