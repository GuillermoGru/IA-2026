"""Almacén vectorial persistente con ChromaDB usando embeddings de Google AI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import chromadb

from app.chunk import Chunk
from app.config import CHROMA_DIR, COLLECTION_NAME


@dataclass(frozen=True)
class Retrieved:
    rank: int
    chunk_id: str
    source: str
    title: str
    section: str
    index: int
    text: str
    score: float


class ChromaStore:
    """Envoltorio sobre ChromaDB persistente.

    Importante: nunca usa el embedder por defecto de Chroma; siempre recibe
    vectores ya calculados con Google AI (`embeddings=`).
    """

    def __init__(
        self,
        persist_dir: Path = CHROMA_DIR,
        collection_name: str = COLLECTION_NAME,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self._get_or_create()

    def _get_or_create(self):
        return self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        return self.collection.count()

    def list_sources(self) -> list[str]:
        """Devuelve la lista ordenada de archivos únicos indexados."""
        total = self.count()
        if total == 0:
            return []
        result = self.collection.get(include=["metadatas"])
        metadatas = result.get("metadatas") or []
        sources = {
            meta["source"]
            for meta in metadatas
            if isinstance(meta, dict) and meta.get("source")
        }
        return sorted(sources)

    def delete_source(self, source: str) -> int:
        """Elimina todos los chunks de un archivo para permitir reindexarlo limpio."""
        existing = self.collection.get(where={"source": source}, include=[])
        ids = existing.get("ids") or []
        if ids:
            self.collection.delete(ids=ids)
        return len(ids)

    def reset(self) -> None:
        """Vacía completamente la colección y la vuelve a crear."""
        try:
            self.client.delete_collection(name=self.collection_name)
        except Exception:
            pass
        self.collection = self._get_or_create()

    def upsert_chunks(
        self,
        chunks: list[Chunk],
        embeddings: list[list[float]],
    ) -> int:
        """Guarda chunks y sus embeddings de Google AI en ChromaDB."""
        if not chunks:
            return 0
        if len(chunks) != len(embeddings):
            raise ValueError("La cantidad de chunks y embeddings no coincide.")

        ids = [c.id for c in chunks]
        documents = [c.text for c in chunks]
        metadatas = [
            {
                "source": c.source,
                "title": c.doc_title,
                "section": c.section,
                "chunk_index": c.index,
            }
            for c in chunks
        ]

        # Insertar en lotes para no exceder límites internos de SQLite/Chroma
        step = 200
        for start in range(0, len(chunks), step):
            end = start + step
            self.collection.upsert(
                ids=ids[start:end],
                documents=documents[start:end],
                embeddings=embeddings[start:end],
                metadatas=metadatas[start:end],
            )
        return len(chunks)

    def search(
        self,
        query_embedding: list[float],
        k: int = 4,
        source: str | None = None,
    ) -> list[Retrieved]:
        """Recupera los top-k vecinos más cercanos usando similitud coseno."""
        total = self.count()
        if total == 0:
            return []

        n_results = min(max(1, k), total)
        query_kwargs: dict = {
            "query_embeddings": [query_embedding],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if source:
            query_kwargs["where"] = {"source": source}

        results = self.collection.query(**query_kwargs)
        ids = (results.get("ids") or [[]])[0]
        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        dists = (results.get("distances") or [[]])[0]

        hits: list[Retrieved] = []
        for rank, (cid, doc, meta, dist) in enumerate(zip(ids, docs, metas, dists), start=1):
            meta = meta or {}
            # En espacio coseno de Chroma, distance = 1 - cosine_similarity
            score = round(max(0.0, 1.0 - float(dist)), 4)
            hits.append(
                Retrieved(
                    rank=rank,
                    chunk_id=str(cid),
                    source=str(meta.get("source", "")),
                    title=str(meta.get("title", "")),
                    section=str(meta.get("section", "")),
                    index=int(meta.get("chunk_index", 0)),
                    text=str(doc),
                    score=score,
                )
            )

        hits.sort(key=lambda h: -h.score)
        return hits
