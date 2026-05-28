from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)

MB_USER_AGENT = "CineMatchRecsys/1.0 (soundtrack feature; local demo)"
_last_mb_request = 0.0


def _clean_movie_title(title: str) -> str:
    t = re.sub(r"\s*\(\d{4}\)\s*$", "", (title or "").strip())
    m = re.match(r"^(.+),\s*The$", t, re.IGNORECASE)
    if m:
        return f"The {m.group(1).strip()}"
    return t


def _rate_limit_mb() -> None:
    global _last_mb_request
    elapsed = time.monotonic() - _last_mb_request
    if elapsed < 1.05:
        time.sleep(1.05 - elapsed)
    _last_mb_request = time.monotonic()


def load_song_cache(data_dir: Path) -> dict[str, list[dict]]:
    path = data_dir / "song_cache.json"
    if path.exists():
        return json.loads(path.read_text())
    return {}


def save_song_cache(data_dir: Path, cache: dict[str, list[dict]]) -> None:
    path = data_dir / "song_cache.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, indent=2))


def load_song_seeds(data_dir: Path) -> dict:
    path = data_dir / "song_seeds.json"
    if path.exists():
        return json.loads(path.read_text())
    return {"mood": {}, "genre": {}}


def _mb_fetch_release_tracks(movie_title: str, limit: int = 6) -> list[dict]:
    """Look up soundtrack-style releases on MusicBrainz (free, rate-limited)."""
    clean = _clean_movie_title(movie_title)
    if not clean:
        return []
    query = quote(f'release:"{clean}" AND (soundtrack OR motion picture)')
    search_url = f"https://musicbrainz.org/ws/2/release?query={query}&fmt=json&limit=3"
    _rate_limit_mb()
    try:
        req = Request(search_url, headers={"User-Agent": MB_USER_AGENT, "Accept": "application/json"})
        with urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode())
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as e:
        logger.debug("MusicBrainz release search failed for %r: %s", clean, e)
        return []

    releases = data.get("releases") or []
    if not releases:
        query2 = quote(f'release:"{clean}"')
        search_url2 = f"https://musicbrainz.org/ws/2/release?query={query2}&fmt=json&limit=2"
        _rate_limit_mb()
        try:
            req = Request(search_url2, headers={"User-Agent": MB_USER_AGENT, "Accept": "application/json"})
            with urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode())
            releases = data.get("releases") or []
        except (HTTPError, URLError, TimeoutError, json.JSONDecodeError):
            return []

    songs: list[dict] = []
    for rel in releases[:2]:
        mbid = rel.get("id")
        if not mbid:
            continue
        detail_url = f"https://musicbrainz.org/ws/2/release/{mbid}?inc=recordings&fmt=json"
        _rate_limit_mb()
        try:
            req = Request(detail_url, headers={"User-Agent": MB_USER_AGENT, "Accept": "application/json"})
            with urlopen(req, timeout=12) as resp:
                detail = json.loads(resp.read().decode())
        except (HTTPError, URLError, TimeoutError, json.JSONDecodeError):
            continue

        album = detail.get("title") or rel.get("title") or clean
        media = detail.get("media") or []
        for medium in media:
            for track in medium.get("tracks") or []:
                rec = track.get("recording") or {}
                title = rec.get("title") or track.get("title")
                if not title:
                    continue
                artist = "Soundtrack"
                ac = rec.get("artist-credit") or []
                if ac and ac[0].get("name"):
                    artist = ac[0]["name"]
                songs.append({
                    "title": str(title),
                    "artist": str(artist),
                    "album": str(album),
                    "reason": f"From the {clean} soundtrack",
                })
                if len(songs) >= limit:
                    return songs
    return songs


def _seed_songs_for_movie(genres: str, mood: str | None, seeds: dict, limit: int) -> list[dict]:
    out: list[dict] = []
    genre_list = [g.strip() for g in (genres or "").split("|") if g.strip() and g != "(no genres listed)"]
    genre_map = seeds.get("genre") or {}
    for g in genre_list:
        for entry in genre_map.get(g, [])[:2]:
            row = dict(entry)
            row.setdefault("reason", f"Popular on {g} soundtracks")
            out.append(row)
            if len(out) >= limit:
                return out

    if mood and mood in (seeds.get("mood") or {}):
        for entry in seeds["mood"][mood][:3]:
            row = dict(entry)
            row.setdefault("reason", f"Matches your {mood} mood")
            out.append(row)

    for entry in genre_map.get("default", [])[:2]:
        out.append(dict(entry))
    return out[:limit]


def songs_for_movies(
    movies: list[dict],
    data_dir: Path,
    mood: str | None = None,
    *,
    per_movie_limit: int = 5,
    total_limit: int = 15,
    use_network: bool = True,
) -> list[dict]:
    """
    movies: list of {item_id, title, genres}
    Returns deduplicated song dicts with source_movie_id / source_movie_title.
    """
    cache = load_song_cache(data_dir)
    seeds = load_song_seeds(data_dir)
    combined: list[dict] = []
    seen: set[str] = set()

    def _add(song: dict, movie: dict) -> None:
        key = f"{song.get('title','').lower()}|{song.get('artist','').lower()}"
        if key in seen:
            return
        seen.add(key)
        combined.append({
            "title": song.get("title", "Unknown"),
            "artist": song.get("artist", "Unknown"),
            "album": song.get("album"),
            "reason": song.get("reason", ""),
            "source_movie_id": movie["item_id"],
            "source_movie_title": movie.get("title", ""),
        })

    for movie in movies:
        iid = int(movie["item_id"])
        title = str(movie.get("title", ""))
        genres = str(movie.get("genres", ""))
        cache_key = str(iid)
        cached = cache.get(cache_key)

        tracks: list[dict] = []
        if cached:
            tracks = cached
        else:
            if use_network:
                tracks = _mb_fetch_release_tracks(title, limit=per_movie_limit)
            if len(tracks) < 2:
                tracks = _seed_songs_for_movie(genres, mood, seeds, per_movie_limit)
            if tracks and use_network:
                cache[cache_key] = tracks
                save_song_cache(data_dir, cache)

        for t in tracks[:per_movie_limit]:
            _add(t, movie)
            if len(combined) >= total_limit:
                return combined

    return combined[:total_limit]
