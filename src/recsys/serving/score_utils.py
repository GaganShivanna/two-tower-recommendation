from __future__ import annotations

import math


def _sigmoid(x: float) -> float:
    x = max(-20.0, min(20.0, x))
    return 1.0 / (1.0 + math.exp(-x))


def to_display_scores(raw_scores: list[float]) -> list[float]:
    """
    Convert raw retrieval similarities or reranker logits into 0–1 match scores for the UI.
    Reranker outputs are unbounded logits (often negative); retrieval scores are usually in [0, 1].
    """
    if not raw_scores:
        return []
    vals = [float(s) for s in raw_scores]

    if any(v < 0 or v > 1.0 for v in vals):
        vals = [_sigmoid(v) for v in vals]

    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-6:
        return [round(max(0.0, min(1.0, v)), 3) for v in vals]
    return [round((v - lo) / (hi - lo), 3) for v in vals]
