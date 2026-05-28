from __future__ import annotations

import json
import logging
import os
import re
import threading
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

import pandas as pd

logger = logging.getLogger(__name__)
_cache_lock = threading.Lock()

WIKI_USER_AGENT = "CineMatchRecsys/1.0 (educational; +https://github.com/local/recsys)"


def load_poster_cache(data_dir: Path) -> dict[str, str]:
    path = data_dir / "poster_cache.json"
    if path.exists():
        return json.loads(path.read_text())
    return {}


def save_poster_cache(data_dir: Path, cache: dict[str, str]) -> None:
    path = data_dir / "poster_cache.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, indent=2))


def local_poster_path(item_id: int) -> str:
    return f"/posters/{item_id}"


def _clean_title(title: str) -> str:
    t = re.sub(r"\s*\(\d{4}\)\s*$", "", (title or "").strip())
    m = re.match(r"^(.+),\s*The$", t, re.IGNORECASE)
    if m:
        return f"The {m.group(1).strip()}"
    return t


def fetch_tmdb_poster_url(tmdb_id: int, api_key: str) -> str | None:
    url = f"https://api.themoviedb.org/3/movie/{int(tmdb_id)}?api_key={api_key}"
    try:
        req = Request(url, headers={"Accept": "application/json"})
        with urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode())
        path = data.get("poster_path")
        if path:
            return f"https://image.tmdb.org/t/p/w342{path}"
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as e:
        logger.debug("TMDB poster fetch failed for %s: %s", tmdb_id, e)
    return None


def _title_to_slug_candidates(title: str) -> list[str]:
    """MovieLens titles → Wikipedia REST slugs (e.g. 'Toy Story (1995)' → Toy_Story)."""
    base = _clean_title(title)
    if not base:
        return []
    year_m = re.search(r"\((\d{4})\)", title or "")
    year = year_m.group(1) if year_m else ""
    slug_base = base.replace(" ", "_")
    candidates: list[str] = []
    if year:
        candidates.append(f"{slug_base}_({year}_film)")
        candidates.append(f"{slug_base}_({year})")
    candidates.append(slug_base)
    return candidates


def _rest_summary_thumbnail(slug: str) -> str | None:
    path = quote(slug, safe="_,()%")
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{path}"
    try:
        req = Request(url, headers={"User-Agent": WIKI_USER_AGENT})
        with urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode())
        thumb = data.get("thumbnail") or {}
        return thumb.get("source") or thumb.get("url")
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError):
        return None


def fetch_wikipedia_poster_url(title: str) -> str | None:
    """Free fallback using Wikipedia REST (no API key)."""
    for slug in _title_to_slug_candidates(title):
        thumb = _rest_summary_thumbnail(slug)
        if thumb:
            return thumb
    return None


def resolve_poster_url(
    item_id: int,
    title: str,
    data_dir: Path,
    tmdb_id: int | None = None,
    *,
    allow_network: bool = True,
) -> str | None:
    """Return a remote image URL and persist to cache, or None to use SVG fallback."""
    key = str(item_id)
    cache = load_poster_cache(data_dir)
    if key in cache and cache[key]:
        return cache[key]

    if not allow_network:
        return None

    remote: str | None = None
    tmdb_key = os.environ.get("TMDB_API_KEY", "").strip()
    if tmdb_key and tmdb_id is not None and not (isinstance(tmdb_id, float) and pd.isna(tmdb_id)):
        remote = fetch_tmdb_poster_url(int(tmdb_id), tmdb_key)

    if not remote:
        remote = fetch_wikipedia_poster_url(title)

    if remote:
        with _cache_lock:
            cache = load_poster_cache(data_dir)
            cache[key] = remote
            save_poster_cache(data_dir, cache)
        return remote
    return None


def poster_url_for_item(
    item_id: int,
    title: str,
    tmdb_id: int | None,
    cache: dict[str, str],
) -> str:
    key = str(item_id)
    if key in cache and cache[key]:
        return cache[key]
    return local_poster_path(item_id)


def build_poster_svg(title: str, item_id: int) -> str:
    hue = (item_id * 47) % 360
    hue2 = (hue + 40) % 360
    safe_title = re.sub(r"[<>&\"']", "", (title or f"Movie {item_id}")[:42])
    if len(title or "") > 42:
        safe_title += "…"
    initial = re.sub(r"[^A-Za-z0-9]", "", (title or "M"))[:1].upper() or "M"
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="300" height="450" viewBox="0 0 300 450">
  <defs>
    <linearGradient id="g" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" style="stop-color:hsl({hue},45%,22%)"/>
      <stop offset="100%" style="stop-color:hsl({hue2},55%,12%)"/>
    </linearGradient>
  </defs>
  <rect width="300" height="450" fill="url(#g)"/>
  <text x="150" y="200" text-anchor="middle" font-family="system-ui,sans-serif" font-size="72" font-weight="700" fill="#f5c542">{initial}</text>
  <text x="150" y="320" text-anchor="middle" font-family="system-ui,sans-serif" font-size="14" fill="#e8e0f0">{safe_title}</text>
</svg>"""


def lookup_tmdb_id(item_id: int, items_df: pd.DataFrame | None) -> int | None:
    if items_df is None or "tmdb_id" not in items_df.columns:
        return None
    try:
        val = items_df.set_index("item_id").at[item_id, "tmdb_id"]
        if pd.isna(val):
            return None
        return int(val)
    except (KeyError, TypeError, ValueError):
        return None


def enrich_items_with_posters(items: list[dict], items_df: pd.DataFrame | None, data_dir: Path) -> list[dict]:
    cache = load_poster_cache(data_dir)
    for item in items:
        iid = item["item_id"]
        tid = lookup_tmdb_id(iid, items_df)
        item["poster_url"] = poster_url_for_item(iid, item.get("title", ""), tid, cache)
    return items
