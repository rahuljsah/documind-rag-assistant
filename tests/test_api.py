from fastapi.testclient import TestClient

from app.ingestion import chunk_text
from app.main import app

client = TestClient(app)


def test_chunk_text_respects_overlap():
    text = " ".join(f"word{i}" for i in range(100))
    chunks = chunk_text(text, source="test.txt", chunk_size=40, overlap=10)
    assert len(chunks) == 3
    assert chunks[0].chunk_id == "test.txt::chunk-0"


def test_health_and_seeded_documents():
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["chunk_count"] >= 3


def test_ingest_query_and_delete_lifecycle():
    ingest = client.post(
        "/api/ingest",
        json={
            "source": "kubernetes_notes.md",
            "content": (
                "Kubernetes readiness probes control when a pod begins receiving service traffic. "
                "Liveness probes restart unhealthy containers automatically."
            ),
        },
    )
    assert ingest.status_code == 200

    query = client.post(
        "/api/query",
        json={"question": "When does a Kubernetes pod receive traffic?", "top_k": 2},
    )
    assert query.status_code == 200
    data = query.json()
    assert data["citations"][0]["source"] == "kubernetes_notes.md"
    assert "readiness" in data["answer"].lower()

    deleted = client.delete("/api/documents/kubernetes_notes.md")
    assert deleted.status_code == 200
