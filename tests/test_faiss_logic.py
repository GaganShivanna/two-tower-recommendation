"""FAISS-free unit tests (no faiss import)."""


def test_retrieval_config_paths_exist_in_defaults():
    from pathlib import Path

    import yaml

    cfg_path = Path(__file__).parents[1] / "configs" / "default.yaml"
    raw = yaml.safe_load(cfg_path.read_text())
    assert "retrieval" in raw
    assert raw["retrieval"]["top_k"] >= raw["ranking"]["top_k"]
