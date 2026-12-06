# DocuMind

**Agentic RAG over your documents.** Upload PDFs, scanned files or images, ask questions in plain language, and get answers with page-level citations. Every answer is checked against its sources before it is returned.

[![CI](https://github.com/SonalyGanapathy/documind/actions/workflows/ci.yml/badge.svg)](https://github.com/SonalyGanapathy/documind/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**Stack:** Python · FastAPI · LangGraph · LangChain · OpenAI · PostgreSQL + pgvector · Redis · Tesseract OCR · Streamlit · Docker · GitHub Actions

---

## Why this project

A basic RAG pipeline retrieves a few chunks and hopes the LLM uses them well. In practice that fails in three ways: the retrieved chunks are off-topic, the question is worded differently from the document, or the model adds facts the document never stated. DocuMind handles each of these with a LangGraph agent instead of a single prompt:

| Problem | How DocuMind handles it |
|---|---|
| Off-topic chunks | An LLM grader scores each retrieved passage and drops the irrelevant ones |
| Question worded differently from the document | If nothing relevant is found, the agent rewrites the search query and retries |
| Hallucinated details | A verifier checks every claim against the passages; unsupported answers are retried and flagged |
| No answer in the documents | The agent says so instead of guessing |

## Architecture

```mermaid
flowchart LR
    UI[Streamlit UI] -->|REST| API[FastAPI]
    API -->|upload| ING[Ingestion<br/>pypdf + Tesseract OCR]
    ING -->|chunks + embeddings| PG[(PostgreSQL<br/>pgvector HNSW)]
    API -->|/ask| CACHE{Redis cache}
    CACHE -->|miss| AGENT[LangGraph agent]
    AGENT -->|similarity search| PG
    AGENT -->|structured outputs| LLM[OpenAI]
```

### Agent workflow

```mermaid
flowchart TD
    START([Question]) --> R[Retrieve top-k chunks]
    R --> G[Grade relevance]
    G -->|relevant chunks| GEN[Generate answer with citations]
    G -->|none relevant| RW[Rewrite query]
    G -->|retries used up| NA[Say: not in documents]
    RW --> R
    GEN --> V[Verify grounding]
    V -->|grounded| END([Answer])
    V -->|not grounded, retries left| RW
    V -->|not grounded, no retries| END
    NA --> END
```

Each LLM step returns a validated Pydantic model through structured outputs, so the workflow never has to parse free text.

## Features

- **Multi-format ingestion:** text PDFs, scanned PDFs (automatic OCR fallback per page), PNG/JPG images, TXT and Markdown
- **pgvector search** with an HNSW index on cosine distance
- **Self-correcting agent:** relevance grading, query rewriting, grounding verification, bounded retries
- **Citations** down to file and page
- **Redis answer cache** with automatic invalidation whenever documents change; the API keeps working if Redis is down
- **Evaluation harness:** LLM-as-judge scoring of correctness, citation accuracy, grounding rate and latency
- **Tested offline:** 25 tests with a deterministic fake LLM and embedder, plus integration tests against real pgvector in CI
- **Production setup:** Docker Compose stack, health checks, non-root container, lint + test + build CI

## Quick start

### With Docker (recommended)

```bash
git clone https://github.com/SonalyGanapathy/documind.git
cd documind
cp .env.example .env          # then add your OPENAI_API_KEY
docker compose up --build
```

- Chat UI: http://localhost:8501
- API docs (Swagger): http://localhost:8000/docs

Upload `sample_docs/northwind_employee_handbook.md` in the UI and ask *"How many days of annual leave do employees get?"*

### Without Docker

Requires Python 3.11+, plus Tesseract and Poppler if you want OCR.

```bash
python -m venv .venv
.venv\Scripts\activate         # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements-dev.txt
cp .env.example .env           # add your key; set VECTOR_BACKEND=memory to skip PostgreSQL

uvicorn app.main:app --reload
streamlit run ui/streamlit_app.py
```

## API

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/documents` | Upload one or more files (multipart) |
| `GET` | `/documents` | List indexed documents |
| `DELETE` | `/documents/{id}` | Remove a document and its chunks |
| `POST` | `/ask` | Ask a question |
| `GET` | `/health` | Service status |

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the deadline for submitting expenses?"}'
```

```json
{
  "answer": "Business expenses must be submitted within 30 days of the expense date.",
  "citations": ["northwind_employee_handbook.md (p. 1)"],
  "grounded": true,
  "rewrites": 0,
  "cached": false,
  "latency_ms": 2140
}
```

## Evaluation

`eval/dataset.jsonl` holds questions with expected answers, including one the documents cannot answer. With the stack running and the sample handbook uploaded:

```bash
python -m eval.run_eval --api http://localhost:8000
```

This writes `eval/results.md` with correctness, citation hit rate, grounded rate and p95 latency.

## Testing

```bash
pytest --cov                  # unit + API tests, no API key or database needed
```

To include the pgvector integration tests, point `TEST_DATABASE_URL` at a PostgreSQL database with the pgvector extension available.

## Project structure

```
app/
  agent.py        LangGraph agent: retrieve, grade, rewrite, generate, verify
  ingest.py       Text extraction, OCR fallback and chunking
  vectorstore.py  pgvector and in-memory stores behind one interface
  cache.py        Redis answer cache with version-based invalidation
  main.py         FastAPI app and endpoints
  config.py       Settings from environment variables
  schemas.py      Request and response models
ui/               Streamlit chat interface
eval/             Evaluation dataset and LLM-as-judge runner
tests/            Unit, API and integration tests
sample_docs/      Demo document
```

## Configuration

All settings come from environment variables (see `.env.example`):

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | | Required |
| `CHAT_MODEL` | `gpt-4o-mini` | Model for grading, rewriting, answering and verifying |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `VECTOR_BACKEND` | `pgvector` | `pgvector` or `memory` |
| `DATABASE_URL` | local PostgreSQL | pgvector database |
| `REDIS_URL` | local Redis | Answer cache |

## Roadmap

- Hybrid search (BM25 + vectors) with reranking
- Streaming answers
- LangSmith tracing and per-request token cost
- Deployment template for Azure Container Apps

## License

MIT
