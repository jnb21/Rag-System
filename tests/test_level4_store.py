import numpy as np
import pytest

from level2_chunk.chunker import Chunk
from level4_store.store import VectorStore

EAST = Chunk("a.pdf", 1, "east")
NORTH = Chunk("a.pdf", 2, "north, caf\u00e9")
QUERY = np.array([0.6, 0.8], dtype=np.float32)


@pytest.fixture
def store():
    return VectorStore([EAST, NORTH], np.eye(2, dtype=np.float32))


def test_search_returns_best_first(store):
    results = store.search(QUERY, top_k=2)
    assert [chunk for chunk, _ in results] == [NORTH, EAST]
    assert [score for _, score in results] == pytest.approx([0.8, 0.6])


def test_top_k_limits_results_and_may_exceed_the_store(store):
    assert len(store.search(QUERY, top_k=1)) == 1
    assert len(store.search(QUERY, top_k=10)) == 2


def test_top_k_must_be_positive(store):
    with pytest.raises(ValueError):
        store.search(QUERY, top_k=0)


def test_save_and_load_round_trip(store, tmp_path):
    path = tmp_path / "index" / "store.npz"
    store.save(path)
    loaded = VectorStore.load(path)
    assert loaded.chunks == store.chunks
    np.testing.assert_array_equal(loaded.vectors, store.vectors)
    assert [file.name for file in path.parent.iterdir()] == ["store.npz"]


def test_chunk_and_vector_counts_must_match():
    with pytest.raises(ValueError):
        VectorStore([EAST], np.eye(2))


def test_empty_store_finds_nothing():
    assert VectorStore([], np.empty((0, 2))).search(QUERY) == []
