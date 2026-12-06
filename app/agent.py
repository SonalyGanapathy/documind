"""DocuMind agent: an agentic RAG workflow built with LangGraph.

Flow:
    retrieve -> grade -> generate -> verify -> END
                  |                    |
                  +--> rewrite <-------+   (when nothing relevant is found,
                  |                         or the answer isn't grounded)
                  +--> no_answer            (after MAX_REWRITES attempts)

The retriever is injected, so the agent can be unit-tested with a fake
retriever and run in production against pgvector.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal, TypedDict

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

# A retriever takes (query, k) and returns the top-k matching chunks.
Retriever = Callable[[str, int], list[Document]]

TOP_K = 6
MAX_REWRITES = 2
NO_ANSWER = "I couldn't find this in the uploaded documents."


# ---------- State ----------


class AgentState(TypedDict, total=False):
    question: str  # the user's original question
    query: str  # the current search query (may be rewritten)
    documents: list[Document]
    answer: str
    citations: list[str]
    grounded: bool
    rewrites: int


# ---------- Structured LLM outputs ----------


class RelevanceGrade(BaseModel):
    relevant: bool = Field(description="True if the passage helps answer the question.")


class CitedAnswer(BaseModel):
    answer: str = Field(description="Answer based only on the passages.")
    citations: list[int] = Field(description="Indices of the passages used, e.g. [0, 2].")


class GroundingCheck(BaseModel):
    grounded: bool = Field(description="True if every claim is supported by the passages.")
    reason: str


class RewrittenQuery(BaseModel):
    query: str


# ---------- Prompts ----------

GRADE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You judge whether a passage is relevant to a question. "
            "Answer relevant=true only if it contains information that helps answer it.",
        ),
        ("human", "Question: {question}\n\nPassage:\n{passage}"),
    ]
)

REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Rewrite the question as a better search query for a document search engine. "
            "Use specific keywords and likely terms from the documents. Do not answer it.",
        ),
        ("human", "Original question: {question}\nPrevious query: {query}"),
    ]
)

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer the question using ONLY the numbered passages. "
            "If they don't contain the answer, say so. Be concise. "
            "List the indices of every passage you used.",
        ),
        ("human", "Question: {question}\n\nPassages:\n{passages}"),
    ]
)

VERIFY_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Check whether the answer is fully supported by the passages. "
            "grounded=false if it contains any claim the passages don't support.",
        ),
        ("human", "Passages:\n{passages}\n\nAnswer:\n{answer}"),
    ]
)


# ---------- Helpers ----------


def _format_passages(docs: list[Document]) -> str:
    return "\n\n".join(f"[{i}] {d.page_content}" for i, d in enumerate(docs))


def _source_label(doc: Document) -> str:
    source = doc.metadata.get("source", "unknown")
    page = doc.metadata.get("page")
    return f"{source} (p. {page})" if page is not None else source


# ---------- Agent ----------


def build_agent(retriever: Retriever, llm: BaseChatModel | None = None):
    """Build and compile the DocuMind LangGraph agent."""
    llm = llm or ChatOpenAI(model="gpt-4o-mini", temperature=0)

    grader = GRADE_PROMPT | llm.with_structured_output(RelevanceGrade)
    rewriter = REWRITE_PROMPT | llm.with_structured_output(RewrittenQuery)
    answerer = ANSWER_PROMPT | llm.with_structured_output(CitedAnswer)
    verifier = VERIFY_PROMPT | llm.with_structured_output(GroundingCheck)

    def retrieve(state: AgentState) -> AgentState:
        query = state.get("query") or state["question"]
        return {"query": query, "documents": retriever(query, TOP_K)}

    def grade(state: AgentState) -> AgentState:
        docs = state.get("documents", [])
        if not docs:
            return {"documents": []}
        grades = grader.batch(
            [{"question": state["question"], "passage": d.page_content} for d in docs]
        )
        return {"documents": [d for d, g in zip(docs, grades, strict=True) if g.relevant]}

    def rewrite(state: AgentState) -> AgentState:
        result = rewriter.invoke({"question": state["question"], "query": state["query"]})
        return {"query": result.query, "rewrites": state.get("rewrites", 0) + 1}

    def generate(state: AgentState) -> AgentState:
        docs = state["documents"]
        result = answerer.invoke(
            {"question": state["question"], "passages": _format_passages(docs)}
        )
        used = sorted({i for i in result.citations if 0 <= i < len(docs)})
        return {
            "answer": result.answer,
            "citations": list(dict.fromkeys(_source_label(docs[i]) for i in used)),
        }

    def verify(state: AgentState) -> AgentState:
        result = verifier.invoke(
            {"passages": _format_passages(state["documents"]), "answer": state["answer"]}
        )
        return {"grounded": result.grounded}

    def no_answer(state: AgentState) -> AgentState:
        return {"answer": NO_ANSWER, "citations": [], "grounded": True}

    def after_grade(state: AgentState) -> Literal["generate", "rewrite", "no_answer"]:
        if state.get("documents"):
            return "generate"
        if state.get("rewrites", 0) < MAX_REWRITES:
            return "rewrite"
        return "no_answer"

    def after_verify(state: AgentState) -> Literal["rewrite", "__end__"]:
        if not state.get("grounded") and state.get("rewrites", 0) < MAX_REWRITES:
            return "rewrite"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade", grade)
    graph.add_node("rewrite", rewrite)
    graph.add_node("generate", generate)
    graph.add_node("verify", verify)
    graph.add_node("no_answer", no_answer)

    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", after_grade)
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("generate", "verify")
    graph.add_conditional_edges("verify", after_verify)
    graph.add_edge("no_answer", END)

    return graph.compile()


def ask(agent, question: str) -> dict:
    """Run the agent and return a clean response for the API."""
    result = agent.invoke({"question": question, "rewrites": 0})
    return {
        "answer": result["answer"],
        "citations": result.get("citations", []),
        "grounded": result.get("grounded", False),
        "rewrites": result.get("rewrites", 0),
    }
