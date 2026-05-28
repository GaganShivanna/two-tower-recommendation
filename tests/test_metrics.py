from recsys.training.metrics import hit_rate_at_k, ndcg_at_k, recall_at_k


def test_recall_at_k():
    assert recall_at_k([1, 2, 3, 4], {2, 5}, k=3) == 0.5
    assert recall_at_k([1, 2, 3], {4}, k=10) == 0.0


def test_hit_rate_at_k():
    assert hit_rate_at_k([1, 2, 3], {2}, k=2) == 1.0
    assert hit_rate_at_k([1, 2, 3], {5}, k=3) == 0.0


def test_ndcg_at_k():
    assert ndcg_at_k([2, 1, 3], {2}, k=3) == 1.0
    assert ndcg_at_k([1, 2, 3], set(), k=3) == 0.0
