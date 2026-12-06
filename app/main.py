"""DocuMind FastAPI application."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile, status

from app.agent import ask, build_agent
from app.cache import AnswerCache
from app.config import Settings, get_settings
from app.ingest import IngestionError, ingest_file
from app.schemas import AskRequest, AskResponse, DocumentOut, HealthResponse
from app.vectorstore import InMemoryVectorStore, PgVectorStore, VectorStore

logger = logging.getLogger("documind")


def _default_store(settings: Settings) -> VectorStore:
    from langchain_openai import OpenAIEmbeddings

    embedder = OpenAIEmbeddings(
        model=settings.embedding_model, api_key=settings.openai_api_key or None
    )
    if settings.vector_backend == "memory":
        return InMemoryVectorStore(embedder)
    return PgVectorStore(settings.database_url, embedder, dim=settings.embedding_dim)


def _default_llm(settings: Settings):
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=settings.chat_model, temperature=0, api_key=settings.openai_api_key or None
    )


def create_app(store: VectorStore | None = None, cache: AnswerCache | None = None, llm=None):
    """Build the app. Tests pass in fakes; production uses the defaults."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings = get_settings()
        logging.basicConfig(
            level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
        )
        app.state.settings = settings
        app.state.store = store or _default_store(settings)
        app.state.cache = cache or AnswerCache.from_url(
            settings.redis_url, settings.cache_ttl_seconds
        )
        app.state.agent = build_agent(app.state.store.search, llm or _default_llm(settings))
        logger.info("DocuMind started (vector backend: %s)", settings.vector_backend)
        yield
        app.state.store.close()

    app = FastAPI(
        title="DocuMind",
        version="1.0.0",
        description="Agentic RAG over your documents: upload files, ask questions, "
        "get grounded answers with citations.",
        lifespan=lifespan,
    )

    def get_store(request: Request) -> VectorStore:
        return request.app.state.store

    def get_cache(request: Request) -> AnswerCache:
        return request.app.state.cache

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health(request: Request) -> HealthResponse:
        return HealthResponse(
            status="ok",
            vector_backend=type(request.app.state.store).__name__,
            cache_enabled=request.app.state.cache.enabled,
        )

    @app.post(
        "/documents",
        response_model=list[DocumentOut],
        status_code=status.HTTP_201_CREATED,
        tags=["documents"],
    )
    def upload_documents(
        request: Request,
        files: list[UploadFile] = File(...),
        store: VectorStore = Depends(get_store),
        cache: AnswerCache = Depends(get_cache),
    ) -> list[DocumentOut]:
        settings: Settings = request.app.state.settings
        max_bytes = settings.max_upload_mb * 1024 * 1024
        results = []
        for upload in files:
            data = upload.file.read()
            if len(data) > max_bytes:
                raise HTTPException(
                    status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    f"'{upload.filename}' is larger than {settings.max_upload_mb} MB.",
                )
            try:
                chunks = ingest_file(
                    upload.filename or "upload",
                    data,
                    settings.chunk_size,
                    settings.chunk_overlap,
                )
            except IngestionError as exc:
                raise HTTPException(422, str(exc)) from exc

            info = store.add_document(upload.filename or "upload", chunks)
            logger.info("Ingested %s: %d chunks", info.filename, info.chunks)
            results.append(DocumentOut(**info.__dict__))

        cache.invalidate()
        return results

    @app.get("/documents", response_model=list[DocumentOut], tags=["documents"])
    def list_documents(store: VectorStore = Depends(get_store)) -> list[DocumentOut]:
        return [DocumentOut(**d.__dict__) for d in store.list_documents()]

    @app.delete(
        "/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["documents"]
    )
    def delete_document(
        document_id: str,
        store: VectorStore = Depends(get_store),
        cache: AnswerCache = Depends(get_cache),
    ) -> None:
        if not store.delete_document(document_id):
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found.")
        cache.invalidate()

    @app.post("/ask", response_model=AskResponse, tags=["qa"])
    def ask_question(
        body: AskRequest, request: Request, cache: AnswerCache = Depends(get_cache)
    ) -> AskResponse:
        start = time.perf_counter()

        cached = cache.get(body.question)
        if cached:
            return AskResponse(
                **cached, cached=True, latency_ms=int((time.perf_counter() - start) * 1000)
            )

        result = ask(request.app.state.agent, body.question)
        cache.set(body.question, result)
        latency = int((time.perf_counter() - start) * 1000)
        logger.info(
            "Answered in %d ms (rewrites=%d, grounded=%s)",
            latency,
            result["rewrites"],
            result["grounded"],
        )
        return AskResponse(**result, cached=False, latency_ms=latency)

    return app


app = create_app()
