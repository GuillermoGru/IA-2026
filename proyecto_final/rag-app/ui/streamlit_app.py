"""Interfaz de usuario en Streamlit (cliente HTTP puro de FastAPI)."""

from __future__ import annotations

import os

import httpx
import streamlit as st

DEFAULT_API_URL = os.getenv("RAG_API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="RAG — Top 100 Películas",
    page_icon="🎬",
    layout="wide",
)


def fetch_health(api_url: str) -> tuple[dict | None, str | None]:
    try:
        resp = httpx.get(f"{api_url.rstrip('/')}/health", timeout=5.0)
        resp.raise_for_status()
        return resp.json(), None
    except httpx.ConnectError:
        return None, (
            f"No se pudo conectar con la API en `{api_url}`. "
            "Iníciala con: `uvicorn app.main:app --reload --port 8000`"
        )
    except Exception as exc:
        return None, f"Error al consultar `/health`: {exc}"


def extract_error_detail(resp: httpx.Response) -> str:
    try:
        data = resp.json()
        if isinstance(data, dict) and "detail" in data:
            return str(data["detail"])
    except Exception:
        pass
    return f"HTTP {resp.status_code}: {resp.text}"


def ingest_folder(
    api_url: str,
    folder: str,
    limit: int,
    chunk_size: int,
    overlap: int,
    max_chunks_per_doc: int,
    reset: bool,
    skip_existing: bool,
) -> tuple[dict | None, str | None]:
    try:
        resp = httpx.post(
            f"{api_url.rstrip('/')}/ingest",
            data={
                "folder": folder,
                "limit": str(limit),
                "chunk_size": str(chunk_size),
                "overlap": str(overlap),
                "max_chunks_per_doc": str(max_chunks_per_doc),
                "reset": str(reset).lower(),
                "skip_existing": str(skip_existing).lower(),
            },
            timeout=300.0,
        )
        if resp.is_error:
            return None, extract_error_detail(resp)
        return resp.json(), None
    except httpx.ConnectError:
        return None, f"API inaccesible en `{api_url}`."
    except Exception as exc:
        return None, f"Error durante la ingesta: {exc}"


def delete_source_doc(api_url: str, source: str) -> tuple[dict | None, str | None]:
    try:
        resp = httpx.delete(f"{api_url.rstrip('/')}/sources/{source}", timeout=15.0)
        if resp.is_error:
            return None, extract_error_detail(resp)
        return resp.json(), None
    except Exception as exc:
        return None, f"Error al eliminar '{source}': {exc}"


def query_api(
    api_url: str,
    question: str,
    top_k: int,
    min_score: float,
    source: str | None,
) -> tuple[dict | None, str | None]:
    payload: dict = {
        "question": question,
        "top_k": top_k,
        "min_score": min_score,
    }
    if source:
        payload["source"] = source

    try:
        resp = httpx.post(
            f"{api_url.rstrip('/')}/query",
            json=payload,
            timeout=60.0,
        )
        if resp.is_error:
            return None, extract_error_detail(resp)
        return resp.json(), None
    except httpx.ConnectError:
        return None, f"API inaccesible en `{api_url}`."
    except Exception as exc:
        return None, f"Error al consultar `/query`: {exc}"


def render_citations(citations: list[dict], abstained: bool) -> None:
    if not citations:
        return
    label = (
        f"Chunks recuperados ({len(citations)}) — sin evidencia suficiente"
        if abstained
        else f"Citas y chunks usados ({len(citations)})"
    )
    with st.expander(label, expanded=not abstained):
        for c in citations:
            section = f" · {c.get('section')}" if c.get("section") else ""
            st.markdown(
                f"**[{c['id']}] `{c['source']}`**{section} — "
                f"similitud: **`{c['score']:.4f}`**"
            )
            st.caption(c["text"])
            st.divider()


if "messages" not in st.session_state:
    st.session_state.messages = []

st.title("🎬 Sistema RAG — Top 100 Películas")

api_url = DEFAULT_API_URL

with st.sidebar:
    health, health_err = fetch_health(api_url)

    if health_err:
        st.error(health_err)
    else:
        col1, col2 = st.columns(2)
        col1.metric("Documentos", health.get("documents_count", 0))
        col2.metric("Chunks", health.get("chunks_count", 0))

    st.divider()
    st.header("Cargar e indexar documentos")

    available_files = (health or {}).get("available_data_files", 100)
    default_limit = min((health or {}).get("default_ingest_limit", 5), max(1, available_files))

    with st.expander("Ajustes de chunking", expanded=False):
        chunk_size = st.number_input("Palabras por chunk", min_value=100, max_value=1000, value=350, step=50)
        overlap = st.number_input("Overlap (palabras)", min_value=0, max_value=300, value=60, step=10)
        max_chunks_per_doc = st.number_input(
            "Máx. chunks por documento (0 = sin límite)",
            min_value=0,
            max_value=200,
            value=12,
            step=2,
            help="Con 12 chunks (~4,000 palabras/película) cubres Ficha técnica, Introducción, Argumento y Reparto cuidando la cuota gratuita.",
        )
        skip_existing = st.checkbox("Omitir ya indexados (ahorra cuota)", value=True)
        reset_index = st.checkbox("Reiniciar índice antes de ingestar", value=False)

    folder_path = st.text_input("Carpeta", value="data")
    limit_docs = st.number_input(
        f"Cantidad de archivos a indexar (disponibles: {available_files})",
        min_value=1,
        max_value=max(1, available_files),
        value=default_limit,
        step=1,
        help="Empieza con pocos archivos (ej. 3-5) para cuidar la cuota gratuita de Google AI.",
    )
    if st.button("Indexar carpeta", type="primary", use_container_width=True, disabled=bool(health_err)):
        with st.spinner(f"Indexando hasta {int(limit_docs)} archivo(s) con Google AI..."):
            res, err = ingest_folder(
                api_url=api_url,
                folder=folder_path,
                limit=int(limit_docs),
                chunk_size=int(chunk_size),
                overlap=int(overlap),
                max_chunks_per_doc=int(max_chunks_per_doc),
                reset=reset_index,
                skip_existing=skip_existing,
            )
        if err:
            st.error(err)
        else:
            st.success(
                f"Indexados: {res['documents_indexed']} docs ({res['chunks_indexed']} chunks). "
                f"Omitidos: {res['documents_skipped']}. "
                f"Total en índice: {res['total_documents']} docs / {res['total_chunks']} chunks."
            )
            for w in res.get("warnings", []):
                st.warning(w)
            st.rerun()

    st.divider()
    st.header("Parámetros de consulta")
    top_k = st.slider("Chunks a recuperar (top-k)", min_value=1, max_value=10, value=4)
    min_score = st.slider(
        "Umbral mínimo de similitud (abstención)",
        min_value=0.0,
        max_value=1.0,
        value=0.55,
        step=0.05,
    )

    indexed_sources = (health or {}).get("sources", [])
    selected_source = st.selectbox(
        "Filtrar por documento (opcional)",
        options=["Todos los documentos"] + indexed_sources,
    )
    source_filter = None if selected_source == "Todos los documentos" else selected_source

    if indexed_sources:
        with st.expander(f"Documentos indexados ({len(indexed_sources)})"):
            for src in indexed_sources:
                c1, c2 = st.columns([4, 1])
                c1.caption(src)
                if c2.button("✕", key=f"del_{src}", help=f"Eliminar {src} del índice"):
                    _, derr = delete_source_doc(api_url, src)
                    if derr:
                        st.error(derr)
                    else:
                        st.rerun()

    if st.button("Limpiar conversación", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# Estados vacíos o bloqueantes visibles en el panel principal
if health_err:
    st.error("La API de FastAPI no está disponible. Iníciala antes de consultar.")
    st.stop()

if not health.get("api_key_configured"):
    st.warning("Configura `GOOGLE_API_KEY` en `rag-app/.env` y reinicia la API para poder indexar y consultar.")

if health.get("chunks_count", 0) == 0:
    st.info(
        "El índice está vacío. Usa la barra lateral izquierda para indexar algunos `.md` "
        "de `data/` (por ejemplo 5 películas) o subir tus propios documentos."
    )

# Mostrar historial del chat
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg.get("abstained"):
            st.warning("El sistema se abstuvo por falta de evidencia suficiente en el corpus.")
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("citations"):
            render_citations(msg["citations"], bool(msg.get("abstained")))

prompt = st.chat_input("Haz una pregunta sobre las películas indexadas...")
if prompt is not None:
    cleaned_prompt = prompt.strip()
    if not cleaned_prompt:
        st.warning("Escribe una pregunta antes de enviar.")
    else:
        st.session_state.messages.append({"role": "user", "content": cleaned_prompt})
        with st.chat_message("user"):
            st.markdown(cleaned_prompt)

        with st.chat_message("assistant"):
            with st.spinner("Buscando evidencia en ChromaDB y generando respuesta..."):
                data, err = query_api(
                    api_url=api_url,
                    question=cleaned_prompt,
                    top_k=top_k,
                    min_score=min_score,
                    source=source_filter,
                )

            if err:
                st.error(err)
                st.session_state.messages.append(
                    {"role": "assistant", "content": f"Error: {err}", "abstained": False, "citations": []}
                )
            else:
                abstained = bool(data.get("abstained", False))
                answer = data.get("answer", "")
                citations = data.get("citations", [])

                if abstained:
                    st.warning("El sistema se abstuvo por falta de evidencia suficiente en el corpus.")
                st.markdown(answer)
                render_citations(citations, abstained)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "abstained": abstained,
                        "citations": citations,
                    }
                )
