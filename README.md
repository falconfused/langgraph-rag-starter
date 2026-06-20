# LangGraph RAG Starter

> Production-flavored **agentic RAG** over your own documents — built with [LangGraph](https://langchain-ai.github.io/langgraph/). Ask questions, get answers **grounded in your docs with citations**, or an honest "I don't know" when the answer isn't there.

This is a clean reference implementation of the pattern most "chat over your docs" projects get wrong: it **grades retrieval relevance** and **refuses to hallucinate** when context is insufficient, and it returns **structured, cited answers** instead of free-form text.

Built by [Vivek Goswami](https://github.com/falconfused) — AI agent engineer.

---

## What it demonstrates

- **Agentic RAG with LangGraph** — a real graph (`retrieve → grade → generate | refuse`), not a single prompt.
- **Grounded, structured output** — every answer is a typed object with `answer`, `citations[]`, and a `grounded` flag (Pydantic + `with_structured_output`).
- **Anti-hallucination guardrail** — a relevance-grading node routes to a refusal when the retrieved context can't support an answer.
- **Two interfaces** — a CLI and a FastAPI service (`/ingest`, `/ask`).
- **Swappable everything** — model, embeddings, vector store, and `top_k` are config-driven.

## Architecture

```mermaid
flowchart LR
    Q[Question] --> R[retrieve]
    R --> G[grade relevance]
    G -->|sufficient| GEN[generate grounded answer]
    G -->|insufficient| REF[refuse honestly]
    GEN --> A[Cited answer]
    REF --> A
```

Documents are chunked, embedded (OpenAI), and stored in a local **Chroma** vector store. At query time the graph retrieves the top-k chunks, asks the model whether they're sufficient, and only then generates a cited answer.

## Quickstart

```bash
# 1. Install
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure
cp .env.example .env        # then add your OPENAI_API_KEY

# 3. Index the sample docs (or drop your own into data/sample_docs/)
python -m src.cli ingest

# 4. Ask
python -m src.cli ask "What is the refund policy?"
```

Example output:

```json
{
  "answer": "Refunds are available within 30 days of purchase...",
  "citations": [
    { "source": "company_faq.md", "snippet": "We offer a full refund within 30 days..." }
  ],
  "grounded": true
}
```

Ask something the docs don't cover and you get `grounded: false` with an honest refusal — by design.

## Run as an API

```bash
uvicorn src.api:app --reload
# POST /ingest                          -> index docs
# POST /ask  {"question": "..."}        -> grounded, cited answer
# GET  /health
```

## Use your own documents

Drop `.md`, `.txt`, or `.pdf` files into `data/sample_docs/` (or point `DOCS_DIR` elsewhere in `.env`) and re-run `ingest`.

## Configuration (`.env`)

| Var | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | — | required |
| `CHAT_MODEL` | `gpt-4o-mini` | answer + grading model |
| `EMBED_MODEL` | `text-embedding-3-small` | embeddings |
| `VECTOR_DIR` | `.chroma` | vector store path |
| `DOCS_DIR` | `data/sample_docs` | source documents |
| `TOP_K` | `4` | chunks retrieved per query |

> **Swap to Claude/Anthropic** in `src/graph.py` by replacing `ChatOpenAI` with `ChatAnthropic` (`pip install langchain-anthropic`) — the structured-output interface is identical.

## Tech

Python · LangGraph · LangChain · OpenAI · Chroma · FastAPI · Pydantic

## Extending it

- Add a reranker between `retrieve` and `grade`.
- Add a "rewrite query and retry" loop when grading fails (corrective RAG).
- Swap Chroma for Pinecone/pgvector for scale.
- Add conversation memory for multi-turn chat.

## License

MIT © Vivek Goswami
