from __future__ import annotations

from recsys.serving.preferences import parse_genres


def apply_genre_diversity(
    ranked: list[tuple[int, float]],
    item_genres: dict[int, str],
    top_k: int,
    max_per_genre: int = 2,
) -> list[tuple[int, float]]:
    """Limit how many picks share the same primary genre."""
    genre_counts: dict[str, int] = {}
    out: list[tuple[int, float]] = []
    for iid, score in ranked:
        if len(out) >= top_k:
            break
        genres = parse_genres(item_genres.get(iid, ""))
        primary = next(iter(genres), "Other") if genres else "Other"
        if genre_counts.get(primary, 0) >= max_per_genre:
            continue
        genre_counts[primary] = genre_counts.get(primary, 0) + 1
        out.append((iid, score))
    for iid, score in ranked:
        if len(out) >= top_k:
            break
        if iid not in {x[0] for x in out}:
            out.append((iid, score))
    return out[:top_k]


def filter_already_seen(
    ranked: list[tuple[int, float]],
    exclude_ids: set[int],
) -> list[tuple[int, float]]:
    return [(iid, s) for iid, s in ranked if iid not in exclude_ids]
