import numpy as np

from tests.conftest import ROOT_DIR, load_isolated

PIPELINE_DIR = ROOT_DIR / "pipeline"


def _load_pipeline():
    return load_isolated("pipeline_module", PIPELINE_DIR / "pipeline.py", PIPELINE_DIR / "config.py")


def test_cosine_top_k_returns_k_indices_sorted_by_similarity():
    pl = _load_pipeline()
    matrix = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.9, 0.1],
        ],
        dtype=np.float32,
    )
    query = np.array([1.0, 0.0], dtype=np.float32)
    top_idx = pl.cosine_top_k(query, matrix, k=2)
    assert list(top_idx) == [0, 2]


def test_cosine_top_k_k_larger_than_corpus_returns_all():
    pl = _load_pipeline()
    matrix = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    query = np.array([1.0, 0.0], dtype=np.float32)
    top_idx = pl.cosine_top_k(query, matrix, k=10)
    assert len(top_idx) == 2


def test_cosine_top_k_handles_zero_vector_without_crashing():
    pl = _load_pipeline()
    matrix = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    query = np.array([1.0, 0.0], dtype=np.float32)
    top_idx = pl.cosine_top_k(query, matrix, k=2)
    assert set(top_idx) == {0, 1}
