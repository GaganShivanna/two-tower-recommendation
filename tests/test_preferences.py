from recsys.serving.preferences import era_match, mood_match_score, parse_genres


def test_mood_match():
    assert mood_match_score("Action|Thriller", "thrilling") > 0
    assert mood_match_score("Comedy", "funny") > 0
    assert mood_match_score("Comedy", "thrilling") == 0


def test_era_match():
    assert era_match(1995, "classic") is True
    assert era_match(2010, "modern") is True
    assert era_match(1995, "modern") is False
    assert era_match(1995, "no_preference") is True


def test_parse_genres():
    assert "Action" in parse_genres("Action|Comedy")
