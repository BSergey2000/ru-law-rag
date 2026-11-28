from fastapi.testclient import TestClient

from lawrag.api import app, get_assistant
from lawrag.graph import Assistant
from tests.test_graph import FakeLLM, FakeRetriever


def test_chat_page_is_served():
    response = TestClient(app).get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert 'fetch("/ask"' in response.text


def test_ask_returns_answer_with_sources_and_keeps_thread():
    assistant = Assistant(FakeRetriever(), FakeLLM())
    app.dependency_overrides[get_assistant] = lambda: assistant
    try:
        client = TestClient(app)
        first = client.post("/ask", json={"question": "Какой срок?"}).json()
        assert "[1] D, ст. 1: «30 дней»" in first["answer"]
        assert first["citations"][0]["citation"] == "D, ст. 1"
        assert first["chunks"][0] == {
            "rank": 1,
            "chunk_id": "D:1:1",
            "source": "D, ст. 1",
            "doc_id": "D",
            "section_id": "1",
            "score": 0.9,
        }
        second = client.post(
            "/ask", json={"question": "А для юрлиц?", "thread_id": first["thread_id"]}
        ).json()
        assert second["thread_id"] == first["thread_id"]
        assert second["standalone_question"] == "Какой срок по закону D для юридических лиц?"
        assert client.post("/ask", json={"question": ""}).status_code == 422
    finally:
        app.dependency_overrides.clear()
