from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

MoodType = Literal["thrilling", "emotional", "funny", "thought-provoking"]
EraType = Literal["classic", "modern", "no_preference"]


class RecommendRequest(BaseModel):
    user_id: int = 0
    history_ids: list[int] = Field(default_factory=list)
    history_len: int | None = None
    user_features: list[float] | None = None
    session_id: str | None = None
    top_k: int | None = None
    # Session onboarding
    session_item_ids: list[int] = Field(default_factory=list, description="1-3 recently watched movies")
    mood: MoodType | None = None
    era: EraType | None = "no_preference"
    fresh_start: bool = Field(
        default=False,
        description="True when user skipped recent movie selection; use mood/era only",
    )

    @field_validator("session_item_ids")
    @classmethod
    def cap_session_items(cls, v: list[int]) -> list[int]:
        return [int(i) for i in v[:3]]


class RecommendItem(BaseModel):
    item_id: int
    score: float
    reason: str
    reason_detail: str = ""
    poster_url: str | None = None
    title: str = ""
    genres: str = ""


class RecommendResponse(BaseModel):
    item_ids: list[int]
    scores: list[float]
    reasons: list[str] = Field(default_factory=list)
    reason_details: list[str] = Field(default_factory=list)
    items: list[RecommendItem] = Field(default_factory=list)
    source: str
    latency_ms: float
    share_token: str | None = None


class MovieRef(BaseModel):
    item_id: int
    title: str = ""
    genres: str = ""


class SongsRequest(BaseModel):
    movie_ids: list[int] = Field(..., min_length=1, max_length=5)
    movies: list[MovieRef] | None = Field(
        default=None,
        description="Movie titles/genres from the UI — used when catalog lookup misses",
    )
    mood: MoodType | None = None

    @field_validator("movie_ids")
    @classmethod
    def unique_movie_ids(cls, v: list[int]) -> list[int]:
        seen: set[int] = set()
        out: list[int] = []
        for i in v:
            i = int(i)
            if i not in seen:
                seen.add(i)
                out.append(i)
        return out


class SongItem(BaseModel):
    title: str
    artist: str
    album: str | None = None
    reason: str = ""
    source_movie_id: int
    source_movie_title: str = ""


class SongsResponse(BaseModel):
    songs: list[SongItem]
    movie_ids: list[int]
    latency_ms: float
