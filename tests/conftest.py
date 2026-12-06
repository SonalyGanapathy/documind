"""Shared test fixtures: a deterministic fake LLM and embedder, so tests run
offline, fast and without an OpenAI key."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

import fakeredis
import pytest
from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableLambda

from app.agent import CitedAnswer, GroundingCheck, RelevanceGrade, RewrittenQuery
from app.cache import AnswerCache
from app.main import create_app
from app.vectorstore import InMemoryVectorStore

STOPWORDS = {
    "what",
    "when",
    "where",
    "which",
    "does",
    "the",
    "how",
    "many",
    "much",
    "is",
    "are",
    "for",
    "and",
    "with",
    "about",
    "this",
    "that",
    "there",
    "from",
    "of",
}


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2} - STOPWORDS


class HashEmbedder:
    """Bag-of-words embedding via feature hashing. Similar text -> similar vectors."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for word, count in Counter(re.findall(r"[a-z0-9]+", text.lower())).items():
            vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += count
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class FakeLLM:
    """Stands in for ChatOpenAI. Supports .with_structured_output() for the
    four schemas the agent uses, with simple deterministic behaviour."""

    def __init__(self, grounded: bool = True):
        self.grounded = grounded
        self.calls: Counter[str] = Counter()

    def with_structured_output(self, schema):
        def respond(prompt_value):
            self.calls[schema.__name__] += 1
            text = prompt_value.to_messages()[-1].content

            if schema is RelevanceGrade:
                question, passage = text.split("\n\nPassage:\n", 1)
                return RelevanceGrade(relevant=bool(words(question) & words(passage)))

            if schema is RewrittenQuery:
                previous = text.split("Previous query: ", 1)[1]
                return RewrittenQuery(query=f"{previous} rewritten")

            if schema is CitedAnswer:
                first = text.split("Passages:\n", 1)[1].split("\n\n[1] ")[0]
                return CitedAnswer(answer=first.removeprefix("[0] "), citations=[0])

            if schema is GroundingCheck:
                return GroundingCheck(grounded=self.grounded, reason="fake")

            raise AssertionError(f"Unexpected schema {schema}")

        return RunnableLambda(respond)


@pytest.fixture
def embedder() -> HashEmbedder:
    return HashEmbedder()


@pytest.fixture
def store(embedder) -> InMemoryVectorStore:
    return InMemoryVectorStore(embedder)


@pytest.fixture
def cache() -> AnswerCache:
    return AnswerCache(fakeredis.FakeRedis(decode_responses=True))


@pytest.fixture
def llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def client(store, cache, llm):
    app = create_app(store=store, cache=cache, llm=llm)
    with TestClient(app) as test_client:
        yield test_client
