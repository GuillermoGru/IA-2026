"""Configuración centralizada de la aplicación RAG."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", str(BASE_DIR / "chroma"))).resolve()

# Cargar variables desde rag-app/.env si existe
load_dotenv(BASE_DIR / ".env")

COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "peliculas_rag")

# Modelos de Google AI
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
GEN_MODEL = os.getenv("GEN_MODEL", "gemini-3.6-flash")

# Parámetros por defecto
DEFAULT_INGEST_LIMIT = int(os.getenv("DEFAULT_INGEST_LIMIT", "5"))
DEFAULT_CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "350"))
DEFAULT_CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "60"))
DEFAULT_MAX_CHUNKS_PER_DOC = int(os.getenv("MAX_CHUNKS_PER_DOC", "12"))
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "20"))
EMBED_BATCH_DELAY = float(os.getenv("EMBED_BATCH_DELAY", "1.5"))

DEFAULT_TOP_K = int(os.getenv("DEFAULT_TOP_K", "4"))
DEFAULT_MIN_SCORE = float(os.getenv("MIN_SCORE", "0.55"))

SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf"}


def get_api_key() -> str:
    """Devuelve la clave de Google AI aceptando GOOGLE_API_KEY o GEMINI_API_KEY."""
    load_dotenv(BASE_DIR / ".env", override=False)
    return (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip()

