from __future__ import annotations

from typing import Literal

Mood = Literal["thrilling", "emotional", "funny", "thought-provoking"]
Era = Literal["classic", "modern", "no_preference"]

MOOD_GENRES: dict[str, list[str]] = {
    "thrilling": ["Action", "Thriller", "Adventure", "Crime", "Horror"],
    "emotional": ["Drama", "Romance"],
    "funny": ["Comedy", "Children"],
    "thought-provoking": ["Sci-Fi", "Documentary", "Mystery", "War", "Film-Noir"],
}

ERA_CLASSIC_BEFORE = 2000


def parse_genres(genres: str) -> set[str]:
    return {g.strip() for g in genres.split("|") if g.strip() and g != "(no genres listed)"}


def mood_match_score(genres: str, mood: str | None) -> float:
    if not mood or mood not in MOOD_GENRES:
        return 0.0
    item_genres = parse_genres(genres)
    target = set(MOOD_GENRES[mood])
    if not item_genres:
        return 0.0
    overlap = len(item_genres & target)
    return overlap / max(len(target), 1)


def era_match(year: int | None, era: str | None) -> bool:
    if not era or era == "no_preference" or year is None:
        return True
    if era == "classic":
        return year < ERA_CLASSIC_BEFORE
    if era == "modern":
        return year >= ERA_CLASSIC_BEFORE
    return True


def era_match_score(year: int | None, era: str | None) -> float:
    return 1.0 if era_match(year, era) else 0.0
