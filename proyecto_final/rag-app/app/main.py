"""API REST con FastAPI para el sistema RAG (ChromaDB + Google AI)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.chunk import (
    Chunk,
    chunk_text,
    list_corpus_files,
    read_bytes_text,
    read_file_text,
)
from app.config import (
    BASE_DIR,
    DATA_DIR,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_INGEST_LIMIT,
    DEFAULT_MAX_CHUNKS_PER_DOC,
    DEFAULT_MIN_SCORE,
    DEFAULT_TOP_K,
    EMBED_MODEL,
    GEN_MODEL,
    get_api_key,
)
from app.embed import GoogleEmbedder, MissingAPIKeyError, _is_rate_limit_error
from app.generate import GeminiGenerator
from app.store import ChromaStore

app = FastAPI(
    title="RAG Top 100 Películas API",
    description=(
        "API RAG con FastAPI, ChromaDB persistente y Google AI "
        "(embeddings + generación con Gemini)."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8501",
        "http://127.0.0.1:8501",
        "*",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

store = ChromaStore()


class HealthResponse(BaseModel):
    status: str
    chroma_ok: bool
    api_key_configured: bool
    chunks_count: int
    documents_count: int
    sources: list[str]
    available_data_files: int
    embed_model: str
    gen_model: str
    default_ingest_limit: int


class IngestResponse(BaseModel):
    documents_indexed: int
    documents_skipped: int
    chunks_indexed: int
    total_documents: int
    total_chunks: int
    sources_indexed: list[str]
    warnings: list[str] = Field(default_factory=list)


class QueryRequest(BaseModel):
    question: str = Field(..., description="Pregunta en lenguaje natural.")
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=20)
    min_score: float = Field(default=DEFAULT_MIN_SCORE, ge=0.0, le=1.0)
    source: str | None = Field(
        default=None,
        description="Filtro opcional para buscar únicamente en un archivo específico.",
    )


class CitationItem(BaseModel):
    id: int
    chunk_id: str
    source: str
    title: str
    section: str
    index: int
    text: str
    score: float


class QueryResponse(BaseModel):
    answer: str
    citations: list[CitationItem]
    abstained: bool


def _resolve_folder(folder: str) -> Path:
    path = Path(folder)
    if not path.is_absolute():
        path = (BASE_DIR / path).resolve()
    return path


def _count_available_data_files() -> int:
    try:
        return len(list_corpus_files(DATA_DIR))
    except FileNotFoundError:
        return 0


def _handle_google_error(exc: Exception) -> HTTPException:
    if isinstance(exc, MissingAPIKeyError):
        return HTTPException(status_code=503, detail=str(exc))
    if _is_rate_limit_error(exc):
        return HTTPException(
            status_code=429,
            detail=(
                "Se alcanzó el límite temporal de la capa gratuita de Google AI. "
                "Espera unos segundos o reduce la cantidad de documentos a ingestar."
            ),
        )
    if "leaked" in str(exc).lower() or "api_key_invalid" in str(exc).lower():
        return HTTPException(
            status_code=401,
            detail="La clave de Google AI es inválida o fue deshabilitada. Verifica tu .env.",
        )
    return HTTPException(status_code=502, detail=f"Error al comunicar con Google AI: {exc}")


@app.get("/health", response_model=HealthResponse, tags=["Estado"])
def health() -> HealthResponse:
    """Confirma que la API y ChromaDB están accesibles y muestra el estado del índice."""
    try:
        chunks_count = store.count()
        sources = store.list_sources()
        chroma_ok = True
    except Exception:
        chunks_count = 0
        sources = []
        chroma_ok = False

    return HealthResponse(
        status="ok" if chroma_ok else "degraded",
        chroma_ok=chroma_ok,
        api_key_configured=bool(get_api_key()),
        chunks_count=chunks_count,
        documents_count=len(sources),
        sources=sources,
        available_data_files=_count_available_data_files(),
        embed_model=EMBED_MODEL,
        gen_model=GEN_MODEL,
        default_ingest_limit=DEFAULT_INGEST_LIMIT,
    )


@app.post("/ingest", response_model=IngestResponse, tags=["Ingesta"])
async def ingest(
    files: Annotated[list[UploadFile] | None, File()] = None,
    folder: Annotated[str | None, Form()] = None,
    limit: Annotated[int | None, Form()] = None,
    chunk_size: Annotated[int, Form()] = DEFAULT_CHUNK_SIZE,
    overlap: Annotated[int, Form()] = DEFAULT_CHUNK_OVERLAP,
    max_chunks_per_doc: Annotated[int, Form()] = DEFAULT_MAX_CHUNKS_PER_DOC,
    reset: Annotated[bool, Form()] = False,
    skip_existing: Annotated[bool, Form()] = True,
) -> IngestResponse:
    """Ingesta archivos subidos o una carpeta local (por defecto `data/` con `limit=5`).

    Parte el texto en chunks con overlap, calcula embeddings con Google AI en lotes
    y persiste en ChromaDB documento por documento (seguro ante límites de cuota).
    """
    if chunk_size < 50 or chunk_size > 2000:
        raise HTTPException(status_code=400, detail="chunk_size debe estar entre 50 y 2000.")
    if overlap < 0 or overlap >= chunk_size:
        raise HTTPException(
            status_code=400,
            detail="overlap debe ser >= 0 y menor que chunk_size.",
        )
    if max_chunks_per_doc < 0:
        raise HTTPException(
            status_code=400,
            detail="max_chunks_per_doc debe ser >= 0 (0 = sin límite).",
        )

    try:
        embedder = GoogleEmbedder()
    except MissingAPIKeyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    if reset:
        store.reset()

    existing_sources = set(store.list_sources())
    docs_to_process: list[tuple[str, list[Chunk]]] = []
    documents_skipped = 0
    warnings: list[str] = []

    uploaded_files = [f for f in (files or []) if f.filename]

    # 1. Archivos subidos directamente (multipart)
    for upload in uploaded_files:
        filename = Path(upload.filename).name
        data = await upload.read()
        try:
            text = read_bytes_text(filename, data)
        except ValueError as exc:
            warnings.append(str(exc))
            continue

        doc_chunks = chunk_text(text, source=filename, size=chunk_size, overlap=overlap)
        if max_chunks_per_doc > 0:
            doc_chunks = doc_chunks[:max_chunks_per_doc]
        if not doc_chunks:
            warnings.append(f"'{filename}' no produjo chunks (archivo vacío).")
            continue

        docs_to_process.append((filename, doc_chunks))

    # 2. Carpeta local (si se indicó `folder`, o si no se subió ningún archivo)
    if folder or not uploaded_files:
        target_folder = _resolve_folder(folder) if folder else DATA_DIR
        effective_limit = limit if limit is not None else DEFAULT_INGEST_LIMIT
        try:
            corpus_files = list_corpus_files(target_folder, limit=effective_limit)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        for file_path in corpus_files:
            source_name = file_path.name
            if skip_existing and not reset and source_name in existing_sources:
                documents_skipped += 1
                continue

            try:
                text = read_file_text(file_path)
            except ValueError as exc:
                warnings.append(str(exc))
                continue

            doc_chunks = chunk_text(
                text, source=source_name, size=chunk_size, overlap=overlap
            )
            if max_chunks_per_doc > 0:
                doc_chunks = doc_chunks[:max_chunks_per_doc]
            if not doc_chunks:
                warnings.append(f"'{source_name}' no produjo chunks.")
                continue

            docs_to_process.append((source_name, doc_chunks))

    # 3. Incrustar y persistir documento por documento para no perder avance si hay límite de cuota
    chunks_indexed = 0
    sources_indexed: list[str] = []
    for source_name, doc_chunks in docs_to_process:
        try:
            embeddings = embedder.embed_texts([c.text for c in doc_chunks])
        except Exception as exc:
            if sources_indexed:
                warnings.append(
                    f"Se detuvo al procesar '{source_name}' por límite de Google AI; "
                    f"ya quedaron guardados {len(sources_indexed)} documentos."
                )
                break
            raise _handle_google_error(exc) from exc

        if source_name in existing_sources:
            store.delete_source(source_name)

        chunks_indexed += store.upsert_chunks(doc_chunks, embeddings)
        sources_indexed.append(source_name)
        existing_sources.add(source_name)

    current_sources = store.list_sources()
    return IngestResponse(
        documents_indexed=len(sources_indexed),
        documents_skipped=documents_skipped,
        chunks_indexed=chunks_indexed,
        total_documents=len(current_sources),
        total_chunks=store.count(),
        sources_indexed=sources_indexed,
        warnings=warnings,
    )


@app.delete("/sources/{source}", tags=["Ingesta"])
def delete_source(source: str) -> dict:
    """Elimina los chunks de un documento específico sin reconstruir toda la colección."""
    deleted = store.delete_source(source)
    if deleted == 0:
        raise HTTPException(
            status_code=404,
            detail=f"No se encontraron chunks para el archivo '{source}'.",
        )
    return {
        "source": source,
        "chunks_deleted": deleted,
        "total_chunks": store.count(),
    }


@app.post("/query", response_model=QueryResponse, tags=["Consulta"])
def query(req: QueryRequest) -> QueryResponse:
    """Incrusta la pregunta con Google AI, recupera top-k en Chroma y responde con Gemini."""
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="La pregunta no puede estar vacía.")

    if store.count() == 0:
        return QueryResponse(
            answer=(
                "El índice está vacío. Primero ingesta al menos un documento "
                "usando el panel de carga o POST /ingest."
            ),
            citations=[],
            abstained=True,
        )

    try:
        embedder = GoogleEmbedder()
        generator = GeminiGenerator()
    except MissingAPIKeyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    try:
        query_vector = embedder.embed_query(question)
    except Exception as exc:
        raise _handle_google_error(exc) from exc

    retrieved = store.search(
        query_embedding=query_vector,
        k=req.top_k,
        source=req.source or None,
    )

    try:
        gen_result = generator.generate(
            question=question,
            retrieved=retrieved,
            min_score=req.min_score,
        )
    except Exception as exc:
        raise _handle_google_error(exc) from exc

    citations = [
        CitationItem(
            id=item.rank,
            chunk_id=item.chunk_id,
            source=item.source,
            title=item.title,
            section=item.section,
            index=item.index,
            text=item.text,
            score=item.score,
        )
        for item in retrieved
    ]

    return QueryResponse(
        answer=gen_result.answer,
        citations=citations,
        abstained=gen_result.abstained,
    )
