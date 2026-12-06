from langchain_core.documents import Document

from app.agent import MAX_REWRITES, NO_ANSWER, ask, build_agent
from tests.conftest import FakeLLM

REFUND_DOC = Document(
    page_content="Refunds are processed within 14 days of the return being received.",
    metadata={"source": "policy.pdf", "page": 3},
)
SHIPPING_DOC = Document(
    page_content="Standard shipping takes 3 to 5 business days.",
    metadata={"source": "policy.pdf", "page": 1},
)


def static_retriever(docs):
    queries = []

    def retrieve(query, k):
        queries.append(query)
        return docs[:k]

    retrieve.queries = queries
    return retrieve


def test_answers_with_citation_from_relevant_passage():
    agent = build_agent(static_retriever([SHIPPING_DOC, REFUND_DOC]), FakeLLM())

    result = ask(agent, "How long do refunds take?")

    assert "14 days" in result["answer"]
    assert result["citations"] == ["policy.pdf (p. 3)"]
    assert result["grounded"] is True
    assert result["rewrites"] == 0


def test_irrelevant_passages_are_filtered_out():
    llm = FakeLLM()
    agent = build_agent(static_retriever([SHIPPING_DOC, REFUND_DOC]), llm)

    result = ask(agent, "When are refunds processed?")

    # Only the refund passage survives grading, so it's passage [0] for the answerer.
    assert result["answer"].startswith("Refunds are processed")
    assert llm.calls["RelevanceGrade"] == 2


def test_rewrites_query_then_gives_up_when_nothing_relevant():
    retriever = static_retriever([SHIPPING_DOC])
    agent = build_agent(retriever, FakeLLM())

    result = ask(agent, "What is the warranty on batteries?")

    assert result["answer"] == NO_ANSWER
    assert result["citations"] == []
    assert result["rewrites"] == MAX_REWRITES
    assert len(retriever.queries) == MAX_REWRITES + 1
    assert retriever.queries[1].endswith("rewritten")


def test_ungrounded_answer_triggers_retry_and_is_flagged():
    llm = FakeLLM(grounded=False)
    agent = build_agent(static_retriever([REFUND_DOC]), llm)

    result = ask(agent, "How long do refunds take?")

    assert result["grounded"] is False
    assert result["rewrites"] == MAX_REWRITES
    assert llm.calls["GroundingCheck"] == MAX_REWRITES + 1


def test_empty_index_returns_no_answer():
    agent = build_agent(static_retriever([]), FakeLLM())

    result = ask(agent, "Anything at all?")

    assert result["answer"] == NO_ANSWER
