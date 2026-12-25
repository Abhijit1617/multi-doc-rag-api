from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_ask_validation_error():
    response = client.post("/ask", json={"query": "a"})
    assert response.status_code == 422
