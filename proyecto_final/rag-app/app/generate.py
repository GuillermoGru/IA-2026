"""Generación de respuestas ancladas en evidencia con Gemini (Google AI)."""

from __future__ import annotations

import time
from dataclasses import dataclass

from google import genai

from app.config import DEFAULT_MIN_SCORE, GEN_MODEL, get_api_key
from app.embed import MissingAPIKeyError, _is_rate_limit_error
from app.store import Retrieved

ABSTAIN_PREFIX = "SIN_EVIDENCIA:"
DEFAULT_ABSTAIN_MSG = (
    "No tengo evidencia suficiente en los documentos indexados para responder esta pregunta."
)


@dataclass(frozen=True)
class GenerationResult:
    answer: str
    abstained: bool
    prompt: str


def build_prompt(question: str, retrieved: list[Retrieved]) -> str:
    """Arma el prompt con los chunks numerados [1], [2], ... y reglas estrictas."""
    context_lines: list[str] = []
    for item in retrieved:
        header = f"[{item.rank}] (archivo: {item.source} | título: {item.title} | score: {item.score:.4f})"
        context_lines.append(f"{header}\n{item.text}")

    context_block = "\n\n".join(context_lines) if context_lines else "(sin resultados)"

    return (
        "Eres un asistente RAG estricto que responde preguntas en español.\n"
        "Reglas obligatorias:\n"
        "1. Responde ÚNICAMENTE con base en la evidencia del bloque 'Contexto'.\n"
        "2. NO uses conocimiento externo ni inventes datos que no aparezcan explícitamente en el contexto.\n"
        "3. Cita siempre las fuentes usadas entre corchetes, por ejemplo [1] o [1][2].\n"
        "4. Si el contexto NO contiene evidencia suficiente para responder la pregunta, "
        f"inicia tu respuesta exactamente con '{ABSTAIN_PREFIX}' seguido de una frase breve en español "
        "explicando que no hay evidencia suficiente en el corpus.\n\n"
        f"Contexto:\n{context_block}\n\n"
        f"Pregunta: {question}\n\n"
        "Respuesta:"
    )


def _extract_response_text(response) -> str:
    """Extrae solo partes de texto (evita advertencias de thought_signature en modelos con razonamiento)."""
    candidates = getattr(response, "candidates", None) or []
    if candidates:
        content = getattr(candidates[0], "content", None)
        parts = getattr(content, "parts", None) or []
        text = "".join(
            part.text for part in parts if getattr(part, "text", None)
        ).strip()
        if text:
            return text
    return (getattr(response, "text", None) or "").strip()


class GeminiGenerator:
    """Genera respuestas ancladas y controla la abstención cuando falta evidencia."""

    def __init__(self, model: str = GEN_MODEL, max_retries: int = 3) -> None:
        api_key = get_api_key()
        if not api_key:
            raise MissingAPIKeyError(
                "Falta GOOGLE_API_KEY (o GEMINI_API_KEY) en el archivo .env."
            )
        self.model = model
        self.max_retries = max_retries
        self.client = genai.Client(api_key=api_key)

    def generate(
        self,
        question: str,
        retrieved: list[Retrieved],
        min_score: float = DEFAULT_MIN_SCORE,
    ) -> GenerationResult:
        prompt = build_prompt(question, retrieved)

        # Regla 1 de abstención: sin resultados o por debajo del umbral mínimo de similitud.
        # Además evita gastar cuota de generación en la capa gratuita.
        if not retrieved or retrieved[0].score < min_score:
            best = retrieved[0].score if retrieved else 0.0
            msg = (
                f"{DEFAULT_ABSTAIN_MSG} "
                f"(Similitud máxima encontrada: {best:.2f}, umbral mínimo: {min_score:.2f})."
            )
            return GenerationResult(answer=msg, abstained=True, prompt=prompt)

        delay = 2.0
        response = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                )
                break
            except Exception as exc:
                if _is_rate_limit_error(exc) and attempt < self.max_retries:
                    time.sleep(delay)
                    delay = min(delay * 2.0, 20.0)
                    continue
                raise

        raw_answer = _extract_response_text(response)
        if not raw_answer:
            return GenerationResult(
                answer=DEFAULT_ABSTAIN_MSG,
                abstained=True,
                prompt=prompt,
            )

        # Regla 2 de abstención: el propio modelo determina que el contexto no cubre la pregunta.
        if raw_answer.upper().startswith(ABSTAIN_PREFIX):
            cleaned = raw_answer[len(ABSTAIN_PREFIX) :].strip()
            return GenerationResult(
                answer=cleaned or DEFAULT_ABSTAIN_MSG,
                abstained=True,
                prompt=prompt,
            )

        return GenerationResult(answer=raw_answer, abstained=False, prompt=prompt)
