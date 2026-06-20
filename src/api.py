"""FastAPI service — run with: uvicorn src.api:app --reload"""
from fastapi import FastAPI
from pydantic import BaseModel

from .graph import answer_question
from .ingest import ingest
from .schema import GroundedAnswer

app = FastAPI(title="LangGraph RAG Starter", version="1.0.0")


class AskRequest(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ingest")
def ingest_endpoint():
    return {"chunks_indexed": ingest()}


@app.post("/ask", response_model=GroundedAnswer)
def ask_endpoint(req: AskRequest) -> GroundedAnswer:
    return answer_question(req.question)
