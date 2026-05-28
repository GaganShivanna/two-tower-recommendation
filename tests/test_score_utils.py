from recsys.serving.score_utils import to_display_scores


def test_negative_logits_become_positive_display_range():
    raw = [-2.5, -0.3, 1.2, 0.8]
    out = to_display_scores(raw)
    assert all(0 <= s <= 1 for s in out)
    assert out[0] <= out[-1] or max(out) == 1.0


def test_similarity_scores_min_max_normalized():
    raw = [0.2, 0.5, 0.9]
    out = to_display_scores(raw)
    assert out[0] == 0.0
    assert out[-1] == 1.0
