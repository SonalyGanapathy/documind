from pathlib import Path

HANDBOOK = Path(__file__).parents[1] / "sample_docs" / "northwind_employee_handbook.md"


def upload_handbook(client):
    with HANDBOOK.open("rb") as f:
        response = client.post("/documents", files=[("files", (HANDBOOK.name, f, "text/markdown"))])
    assert response.status_code == 201, response.text
    return response.json()[0]


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "vector_backend": "InMemoryVectorStore",
        "cache_enabled": True,
    }


def test_upload_list_and_delete(client):
    doc = upload_handbook(client)
    assert doc["filename"] == HANDBOOK.name
    assert doc["chunks"] > 0

    listed = client.get("/documents").json()
    assert [d["id"] for d in listed] == [doc["id"]]

    assert client.delete(f"/documents/{doc['id']}").status_code == 204
    assert client.get("/documents").json() == []
    assert client.delete(f"/documents/{doc['id']}").status_code == 404


def test_unsupported_upload_returns_422(client):
    response = client.post("/documents", files=[("files", ("sheet.xlsx", b"x", "application/x"))])

    assert response.status_code == 422
    assert "Unsupported file type" in response.json()["detail"]


def test_ask_returns_grounded_answer_with_citation(client):
    upload_handbook(client)

    response = client.post("/ask", json={"question": "How many days of sick leave per year?"})

    assert response.status_code == 200
    body = response.json()
    assert "12 days of sick leave" in body["answer"]
    assert body["citations"] == [f"{HANDBOOK.name} (p. 1)"]
    assert body["grounded"] is True
    assert body["cached"] is False


def test_second_ask_is_served_from_cache(client, llm):
    upload_handbook(client)
    question = {"question": "How many days of sick leave per year?"}

    client.post("/ask", json=question)
    calls_after_first = sum(llm.calls.values())
    second = client.post("/ask", json=question).json()

    assert second["cached"] is True
    assert sum(llm.calls.values()) == calls_after_first


def test_new_upload_invalidates_cache(client):
    upload_handbook(client)
    question = {"question": "How many days of sick leave per year?"}
    client.post("/ask", json=question)

    upload_handbook(client)

    assert client.post("/ask", json=question).json()["cached"] is False


def test_question_validation(client):
    assert client.post("/ask", json={"question": "hi"}).status_code == 422
