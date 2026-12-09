from fastapi.testclient import TestClient

from app.main import app


def test_health():
    # wymaga działającej bazy: docker compose up -d
    response = TestClient(app).get("/health")
    assert response.status_code == 200, response.json()
    assert response.json()["status"] == "ok"
