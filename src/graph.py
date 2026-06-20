"""Agentic RAG graph: retrieve -> grade relevance -> generate grounded answer | refuse."""
from typing import TypedDict

from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from . import config
from .ingest import build_vectorstore
from .schema import GroundedAnswer

# Module-level singletons — stateless, shared across requests.
_llm = ChatOpenAI(model=config.CHAT_MODEL, temperature=0, api_key=config.OPENAI_API_KEY)


class _Relevance(BaseModel):
    sufficient: bool = Field(
        description="True if the context contains enough information to answer the question."
    )


_grader = _llm.with_structured_output(_Relevance)
_answerer = _llm.with_structured_output(GroundedAnswer)


class RAGState(TypedDict):
    question: str
    documents: list[Document]
    relevant: bool
    result: GroundedAnswer


def _format_context(docs: list[Document]) -> str:
    return "\n\n".join(
        f"[source: {d.metadata.get('source', '?')}]\n{d.page_content}" for d in docs
    )


def retrieve(state: RAGState) -> RAGState:
    docs = build_vectorstore().similarity_search(state["question"], k=config.TOP_K)
    return {**state, "documents": docs}


def grade(state: RAGState) -> RAGState:
    """Decide whether retrieved context can actually answer the question."""
    if not state["documents"]:
        return {**state, "relevant": False}
    verdict = _grader.invoke(
        "Decide whether the CONTEXT contains enough information to answer the QUESTION.\n\n"
        f"QUESTION: {state['question']}\n\nCONTEXT:\n{_format_context(state['documents'])}"
    )
    return {**state, "relevant": verdict.sufficient}


def generate(state: RAGState) -> RAGState:
    """Produce a structured, cited answer grounded strictly in the context."""
    system = (
        "You are a precise assistant. Answer the QUESTION using ONLY the CONTEXT. "
        "Cite the [source: ...] labels you used. If the context does not fully support "
        "an answer, set grounded=false and state what is missing. Never invent facts."
    )
    result = _answerer.invoke(
        f"{system}\n\nQUESTION: {state['question']}\n\nCONTEXT:\n{_format_context(state['documents'])}"
    )
    return {**state, "result": result}


def refuse(state: RAGState) -> RAGState:
    return {
        **state,
        "result": GroundedAnswer(
            answer="I don't have enough information in the provided documents to answer that.",
            citations=[],
            grounded=False,
        ),
    }


def _route(state: RAGState) -> str:
    return "generate" if state["relevant"] else "refuse"


def _build_graph():
    g = StateGraph(RAGState)
    g.add_node("retrieve", retrieve)
    g.add_node("grade", grade)
    g.add_node("generate", generate)
    g.add_node("refuse", refuse)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", _route, {"generate": "generate", "refuse": "refuse"})
    g.add_edge("generate", END)
    g.add_edge("refuse", END)
    return g.compile()


# Compiled once, reused for every request.
graph = _build_graph()


def answer_question(question: str) -> GroundedAnswer:
    final = graph.invoke({"question": question, "documents": [], "relevant": False})
    return final["result"]
