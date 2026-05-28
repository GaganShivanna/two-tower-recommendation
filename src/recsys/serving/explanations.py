from __future__ import annotations

from recsys.serving.preferences import era_match, mood_match_score, parse_genres


def build_reason_detail(
    reason: str,
    title: str,
    genres: str,
    year: int | None,
    mood: str | None,
    era: str | None,
    session_titles: list[str],
) -> str:
    if reason == "session context" and session_titles:
        return f"Similar taste to {session_titles[0]}" + (
            f" and {len(session_titles) - 1} other pick(s) you chose today."
            if len(session_titles) > 1
            else " from your session picks."
        )
    if reason == "history":
        return "Aligns with movies you've rated highly in your MovieLens profile."
    g = parse_genres(genres)
    parts = []
    if mood:
        m = mood_match_score(genres, mood)
        if m > 0:
            parts.append(f"fits your {mood} mood")
    if era and era != "no_preference" and year and era_match(year, era):
        parts.append(f"matches your {era} era preference")
    if g:
        parts.append(f"genres include {', '.join(sorted(g)[:3])}")
    if parts:
        return "Preference match: " + ", ".join(parts) + "."
    return f"A strong neural match for “{title}” based on your current session."
