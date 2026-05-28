import platform

import pytest

# FAISS + PyTorch OpenMP conflict can abort on macOS
if platform.system() == "Darwin":
    pytest.skip("FAISS integration tests skipped on macOS (OpenMP conflict)", allow_module_level=True)

import numpy as np

from recsys.retrieval.faiss_index import FaissRetriever


def test_faiss_build_and_search():
    dim, n = 32, 50
    rng = np.random.default_rng(0)
    embeddings = rng.standard_normal((n, dim)).astype(np.float32)
    item_ids = np.arange(n)
    retriever = FaissRetriever(embedding_dim=dim, nlist=32, nprobe=4)
    retriever.build(embeddings, item_ids)
    query = embeddings[:2]
    scores, ids = retriever.search(query, top_k=10)
    assert ids.shape == (2, 10)
    assert scores.shape == (2, 10)
