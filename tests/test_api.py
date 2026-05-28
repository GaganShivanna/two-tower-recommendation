from fastapi.testclient import TestClient

from recsys.serving.app import create_app


def test_health_and_fallback_without_artifacts():
    app = create_app(project_root=".")
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert "status" in health.json()

        rec = client.post(
            "/recommend",
            json={"user_id": 0, "history_ids": [0, 1, 2]},
        )
        assert rec.status_code == 200
        body = rec.json()
        assert len(body["item_ids"]) > 0
        assert "reasons" in body
        assert body["source"] in ("fallback", "cache", "ranked", "retrieval_only", "session_ranked", "preference_retrieval")
