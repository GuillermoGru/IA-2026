"""Partición de documentos (.md, .txt, .pdf) en chunks con overlap."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from app.config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, SUPPORTED_EXTENSIONS

_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_title: str
    source: str
    index: int  # posición del chunk dentro del documento
    text: str
    section: str = ""

    @property
    def word_count(self) -> int:
        return len(self.text.split())


def _windows(words: list[str], size: int, overlap: int) -> list[list[str]]:
    """Divide una lista de palabras en ventanas deslizantes con solape."""
    if not words:
        return []
    if len(words) <= size:
        return [words]
    step = max(1, size - overlap)
    windows: list[list[str]] = []
    i = 0
    while i < len(words):
        windows.append(words[i : i + size])
        if i + size >= len(words):
            break
        i += step
    return windows


def extract_title(text: str, source: str) -> str:
    """Extrae el título del primer encabezado H1 o usa el nombre del archivo."""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped[2:].strip()
        if stripped:
            break
    return Path(source).stem.replace("_", " ").strip()


def _split_markdown_sections(text: str) -> list[tuple[str, str]]:
    """Separa un documento Markdown en pares (seccion, contenido)."""
    sections: list[tuple[str, str]] = []
    current_section = "General"
    buffer: list[str] = []

    for line in text.splitlines():
        match = _HEADING_RE.match(line.strip())
        if match:
            level = len(match.group(1))
            heading = match.group(2).strip()
            if level == 1:
                continue
            if buffer:
                body = "\n".join(buffer).strip()
                if body:
                    sections.append((current_section, body))
                buffer = []
            current_section = heading
        else:
            buffer.append(line)

    if buffer:
        body = "\n".join(buffer).strip()
        if body:
            sections.append((current_section, body))

    return sections


def chunk_text(
    text: str,
    source: str,
    size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
    title: str | None = None,
) -> list[Chunk]:
    """Convierte un documento en chunks con solape conservando título y sección."""
    clean = text.strip()
    if not clean:
        return []

    doc_title = title or extract_title(clean, source)
    is_markdown = source.lower().endswith(".md")

    raw_pieces: list[tuple[str, str]] = []
    if is_markdown:
        sections = _split_markdown_sections(clean)
        if sections:
            for section_name, body in sections:
                words = body.split()
                for window in _windows(words, size, overlap):
                    prefix = f"[{doc_title} | {section_name}] "
                    raw_pieces.append((section_name, prefix + " ".join(window)))

    if not raw_pieces:
        words = clean.split()
        for window in _windows(words, size, overlap):
            prefix = f"[{doc_title}] "
            raw_pieces.append(("General", prefix + " ".join(window)))

    chunks: list[Chunk] = []
    for idx, (section_name, piece_text) in enumerate(raw_pieces):
        chunks.append(
            Chunk(
                id=f"{source}::chunk_{idx:04d}",
                doc_title=doc_title,
                source=source,
                index=idx,
                text=piece_text,
                section=section_name,
            )
        )
    return chunks


def read_bytes_text(filename: str, data: bytes) -> str:
    """Extrae texto desde bytes de un archivo .md, .txt o .pdf."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Formato no soportado '{ext}' para '{filename}'. "
            f"Usa: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
        )

    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(data))
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
        text = "\n\n".join(p for p in pages if p)
        if not text.strip():
            raise ValueError(
                f"El PDF '{filename}' no contiene texto extraíble (posiblemente es escaneado)."
            )
        return text

    return data.decode("utf-8", errors="ignore")


def read_file_text(path: Path) -> str:
    """Lee texto desde un archivo local .md, .txt o .pdf."""
    return read_bytes_text(path.name, path.read_bytes())


def list_corpus_files(folder: Path, limit: int | None = None) -> list[Path]:
    """Lista archivos soportados en una carpeta ordenados alfabéticamente."""
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"La carpeta no existe: {folder}")

    files = sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if limit is not None and limit > 0:
        files = files[:limit]
    return files
