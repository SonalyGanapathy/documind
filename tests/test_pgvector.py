"""Integration tests against a real PostgreSQL + pgvector database.

Skipped unless TEST_DATABASE_URL is set (CI provides one via a service container).
"""

import os

import pytest
from langchain_core.documents import Document

from tests.conftest import HashEmbedder

DATABASE_URL = os.getenv("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DATABASE_URL, reason="TEST_DATABASE_URL not set")


@pytest.fixture
def pg_store():
    import psycopg

    from app.vectorstore import PgVectorStore

    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        conn.execute("DROP TABLE IF EXISTS chunks; DROP TABLE IF EXISTS documents;")
    store = PgVectorStore(DATABASE_URL, HashEmbedder(dim=256), dim=256)
    yield store
    store.close()


def test_add_search_delete(pg_store):
    meta = {"source": "hb.md"}
    chunks = [
        Document(page_content="Annual leave is 24 days.", metadata={**meta, "page": 1}),
        Document(page_content="Laptops must be encrypted.", metadata={**meta, "page": 2}),
    ]
    info = pg_store.add_document("hb.md", chunks)

    results = pg_store.search("how many days of annual leave", k=1)
    assert results[0].page_content == "Annual leave is 24 days."
    assert results[0].metadata["page"] == 1

    assert [d.id for d in pg_store.list_documents()] == [info.id]
    assert pg_store.delete_document(info.id) is True
    assert pg_store.search("annual leave", k=5) == []
    assert pg_store.delete_document("not-a-uuid") is False
