from pathlib import Path

from recsys.serving.soundtracks import songs_for_movies


def test_songs_for_movies_offline_seeds():
    data_dir = Path("data/processed")
    if not (data_dir / "song_seeds.json").exists():
        return
    movies = [
        {"item_id": 1, "title": "Toy Story (1995)", "genres": "Adventure|Animation|Children|Comedy|Fantasy"},
        {"item_id": 2, "title": "Jumanji (1995)", "genres": "Adventure|Children|Fantasy"},
    ]
    songs = songs_for_movies(movies, data_dir, mood="funny", use_network=False)
    assert len(songs) > 0
    assert songs[0]["title"]
    assert songs[0]["artist"]
    assert "source_movie_id" in songs[0]
