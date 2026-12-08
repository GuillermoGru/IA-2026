"""Cliente de embeddings usando Google AI (google-genai) con batching y reintentos."""

from __future__ import annotations

import math
import re
import time
from typing import Sequence

from google import genai

from app.config import (
    EMBED_BATCH_DELAY,
    EMBED_BATCH_SIZE,
    EMBED_MODEL,
    get_api_key,
)

_RETRY_DELAY_RE = re.compile(
    r"(?:retry(?:\s+in|Delay['\"]?\s*[:=]\s*['\"]?))\s*(\d+(?:\.\d+)?)s",
    re.IGNORECASE,
)


class MissingAPIKeyError(RuntimeError):
    """Se lanza cuando no está configurada GOOGLE_API_KEY / GEMINI_API_KEY."""


def _is_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(tok in msg for tok in ("429", "resource_exhausted", "quota", "rate limit"))


def _parse_retry_delay(exc: Exception, fallback: float) -> float:
    """Extrae el tiempo de espera sugerido por Google AI en errores 429."""
    match = _RETRY_DELAY_RE.search(str(exc))
    if match:
        return min(float(match.group(1)) + 2.0, 70.0)
    return fallback


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Similitud coseno entre dos vectores (útil para pruebas rápidas)."""
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class GoogleEmbedder:
    """Genera embeddings con un único modelo de Google AI para documentos y preguntas."""

    def __init__(
        self,
        model: str = EMBED_MODEL,
        batch_size: int = EMBED_BATCH_SIZE,
        batch_delay: float = EMBED_BATCH_DELAY,
        max_retries: int = 4,
    ) -> None:
        api_key = get_api_key()
        if not api_key:
            raise MissingAPIKeyError(
                "Falta GOOGLE_API_KEY (o GEMINI_API_KEY) en el archivo .env."
            )
        self.model = model
        self.batch_size = max(1, batch_size)
        self.batch_delay = max(0.0, batch_delay)
        self.max_retries = max_retries
        self.client = genai.Client(api_key=api_key)

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        delay = 5.0
        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.models.embed_content(
                    model=self.model,
                    contents=batch,
                )
                return [list(emb.values) for emb in response.embeddings]
            except Exception as exc:
                if _is_rate_limit_error(exc) and attempt < self.max_retries:
                    wait_s = _parse_retry_delay(exc, delay)
                    time.sleep(wait_s)
                    delay = min(delay * 2.0, 65.0)
                    continue
                raise

        raise RuntimeError("No se pudieron generar embeddings tras los reintentos.")

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Incrusta una lista de textos en lotes respetando límites de la capa gratuita."""
        if not texts:
            return []

        vectors: list[list[float]] = []
        total_batches = (len(texts) + self.batch_size - 1) // self.batch_size

        for batch_idx, start in enumerate(range(0, len(texts), self.batch_size)):
            batch = texts[start : start + self.batch_size]
            vectors.extend(self._embed_batch(batch))
            if batch_idx + 1 < total_batches and self.batch_delay > 0:
                time.sleep(self.batch_delay)

        return vectors

    def embed_query(self, text: str) -> list[float]:
        """Incrusta una pregunta usando exactamente el mismo modelo."""
        return self.embed_texts([text])[0]
