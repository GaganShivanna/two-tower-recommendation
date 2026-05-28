from fastapi.testclient import TestClient

from recsys.serving.app import create_app


def test_demo_ui_and_catalog():
    app = create_app(project_root=".")
    with TestClient(app) as client:
        home = client.get("/")
        assert home.status_code == 200
        assert "CineMatch" in home.text

        meta = client.get("/catalog/meta")
        assert meta.status_code == 200
        assert meta.json()["domain"] == "movies"

        search = client.get("/catalog/search?q=Toy")
        assert search.status_code == 200
        assert len(search.json()) > 0

        onboarding = client.get("/catalog/onboarding")
        assert onboarding.status_code == 200
        assert len(onboarding.json()["moods"]) == 4

        users = client.get("/catalog/users?limit=5")
        assert users.status_code == 200
        assert len(users.json()) > 0

        profile = client.get("/catalog/users/0")
        assert profile.status_code == 200
        body = profile.json()
        assert body["user_id"] == 0
        assert "history_ids" in body

        items = client.get("/catalog/items?ids=0,1,2")
        assert items.status_code == 200
        assert len(items.json()) == 3
