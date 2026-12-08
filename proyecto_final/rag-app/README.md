# Sistema RAG — Top 100 Películas Más Taquilleras

Sistema **RAG** (*Retrieval-Augmented Generation*) implementado con **Streamlit + FastAPI + ChromaDB + Google AI** sobre un corpus en Markdown de las **100 películas con mayor recaudación histórica** (Wikipedia en español).

El sistema responde preguntas en español **anclado únicamente en la evidencia recuperada**, muestra citas verificables `[1]`, `[2]`, … con sus puntajes de similitud y **se abstiene** cuando no existe evidencia suficiente en los documentos indexados.

---

## Arquitectura y flujo completo del RAG

```mermaid
flowchart TD
    subgraph UI["Interfaz de Usuario (puerto 8501)"]
        U["Usuario"] --> ST["Streamlit (ui/streamlit_app.py)<br/>Cliente HTTP puro"]
    end

    subgraph API["Backend API (FastAPI - puerto 8000)"]
        ING["POST /ingest"]
        QRY["POST /query"]
        HLT["GET /health"]
    end

    subgraph INGESTA["Pipeline de Ingesta"]
        DATA["Corpus data/ (100 archivos .md)"] --> CHUNK["app/chunk.py<br/>Secciones MD + 350 palabras / 60 overlap"]
        CHUNK --> EMB1["app/embed.py<br/>Google AI: gemini-embedding-001<br/>(lotes + reintentos 429)"]
        EMB1 --> DB[("ChromaDB persistente<br/>chroma/ - espacio coseno")]
    end

    subgraph CONSULTA["Pipeline de Consulta y Generación"]
        EMB2["app/embed.py<br/>Mismo modelo: gemini-embedding-001"] --> KNN["app/store.py<br/>Búsqueda top-k por similitud coseno"]
        DB -. "vectores + metadatos" .-> KNN
        KNN --> R1{"¿Sin resultados o<br/>score máx menor a 0.55?"}
        R1 -- "Sí" --> ABS1["Abstención inmediata<br/>abstained = true<br/>(no gasta llamada a Gemini)"]
        R1 -- "No" --> GEN["app/generate.py<br/>Google AI: gemini-3.6-flash<br/>Contexto numerado [1]..[k]"]
        GEN --> R2{"¿Modelo responde<br/>SIN_EVIDENCIA:?"}
        R2 -- "Sí" --> ABS2["Abstención por modelo<br/>abstained = true"]
        R2 -- "No" --> ANS["Respuesta en español con citas [n]<br/>+ chunks y scores visibles"]
    end

    ST -- "HTTP multipart / JSON" --> ING
    ST -- "HTTP JSON" --> QRY
    ST -- "HTTP GET" --> HLT
    ING --> DATA
    QRY --> EMB2
    ABS1 --> ST
    ABS2 --> ST
    ANS --> ST
```

### División de responsabilidades

| Capa | Tecnología | Rol en el camino crítico |
|---|---|---|
| **UI** | **Streamlit** | Indexar documentos desde `data/`, hacer preguntas y visualizar respuestas con citas `[n]`, chunks y scores. **Nunca** accede directo a ChromaDB ni a Google AI. |
| **API** | **FastAPI** | Expone `/health`, `/ingest`, `/query` y `DELETE /sources/{source}` con documentación OpenAPI en `/docs`. |
| **Base vectorial** | **ChromaDB** | Persistencia en disco (`chroma/`), metadatos (`source`, `title`, `section`, `chunk_index`) y búsqueda `top-k` coseno. No usa su embedder por defecto: recibe siempre vectores calculados con Google AI. |
| **Embeddings** | **Google AI (`gemini-embedding-001`)** | Convierte tanto los chunks como las preguntas al mismo espacio vectorial (3,072 dimensiones). |
| **Generación** | **Google AI (`gemini-3.6-flash`)** | Redacta la respuesta en español usando exclusivamente los chunks recuperados y cita `[n]`. |

---

## Estructura de la carpeta

```text
.
├── app/
│   ├── __init__.py
│   ├── config.py        # Lectura de .env y parámetros por defecto
│   ├── chunk.py         # Partición por secciones Markdown con overlap
│   ├── embed.py         # Cliente Google AI con lotes y backoff ante 429
│   ├── store.py         # ChromaDB persistente (coseno, sin embedder por defecto)
│   ├── generate.py      # Generación con Gemini y doble regla de abstención
│   └── main.py          # Endpoints FastAPI + CORS
├── ui/
│   └── streamlit_app.py # Interfaz cliente HTTP hacia FastAPI
├── data/                # 100 archivos .md del Top 100 histórico de taquilla
├── .env.example         # Plantilla de configuración (sin claves)
├── .gitignore           # Ignora .env, venv/, chroma/ y __pycache__/
├── requirements.txt     # Dependencias con versiones probadas
└── README.md
```

*(La carpeta `chroma/` se crea automáticamente al iniciar la API e indexar documentos).*

---

## Paso a paso para instalar y ejecutar

### 1. Entrar a la carpeta del repositorio
```bash
cd rag-app-github
```
*(o el nombre de la carpeta donde clonaste/descargaste el repositorio).*

### 2. Crear y activar el entorno virtual (`venv`)
**En Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**En Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Instalar dependencias
```bash
pip install -r requirements.txt
```

### 4. Obtener tu clave de Google AI y crear `.env`
1. Genera una clave gratuita en [Google AI Studio](https://aistudio.google.com/apikey).
2. Copia `.env.example` a `.env`:
   ```bash
   cp .env.example .env
   ```
3. Abre `.env` y coloca tu clave en `GOOGLE_API_KEY`:
   ```env
   GOOGLE_API_KEY=tu_clave_de_google_ai_aqui
   ```
   *(También se acepta `GEMINI_API_KEY`. Nunca subas `.env` a Git).*

### 5. Levantar la API (Terminal 1 — puerto `8000`)
Con el `venv` activado en la raíz del proyecto:
```bash
uvicorn app.main:app --reload --port 8000
```
* Verifica que esté activa en `http://localhost:8000/health` y revisa la documentación interactiva en `http://localhost:8000/docs`.

### 6. Levantar la interfaz (Terminal 2 — puerto `8501`)
Abre una **segunda terminal** en la misma carpeta con el `venv` activado:
```bash
streamlit run ui/streamlit_app.py
```
Se abrirá automáticamente en `http://localhost:8501`.

### 7. Indexar documentos
1. En la barra lateral de Streamlit deja `Carpeta = data` y `Cantidad de archivos a indexar = 5` (o el número que desees).
2. Pulsa **Indexar carpeta**.
3. En pocos segundos se actualizarán los contadores de **Documentos** y **Chunks** (5 documentos = 60 chunks con el límite por defecto de 12 chunks/doc). El índice se guarda en `chroma/` y persiste aunque reinicies FastAPI.

---

## Estrategia de chunking y regla de abstención

### Chunking (`app/chunk.py`)
* **Tamaño y solape:** ventanas de **350 palabras** con **60 palabras de overlap** (~17 %), respetando primero los encabezados Markdown (`## Ficha técnica`, `## Introducción`, `## Argumento`, `## Reparto`).
* **Prefijo contextual:** cada fragmento inicia con `[Título de la película | Sección]` para que ningún chunk pierda el contexto de a qué película pertenece.

### Doble regla de abstención (`app/generate.py`)
1. **Por umbral de similitud (`min_score`, por defecto `0.55`):** si el índice está vacío o el chunk más cercano tiene similitud coseno `< 0.55`, la API responde inmediatamente con `abstained: true` sin invocar a Gemini (evita alucinaciones y ahorra cuota).
2. **Por verificación del modelo:** si los chunks superan `0.55` (por ejemplo, una pregunta sobre otra película no indexada), el prompt instruye a Gemini a responder únicamente con el contexto y anteponer `SIN_EVIDENCIA:` si el dato no aparece, activando igualmente `abstained: true`.

---

## Cómo hacer pruebas (preguntas válidas vs. abstención)

Con las primeras **5 películas** indexadas (`001_avengers_endgame.md` a `005_ne_zha_2.md`):

### Preguntas que SÍ debe responder (con citas `[n]` y `abstained: false`)
1. `¿Quién dirigió Avengers: Endgame y cuál fue su recaudación mundial?`
2. `¿Cuál fue el presupuesto y el año de estreno de Avatar: The Way of Water?`
3. `¿Qué posición ocupa Ne Zha 2 en el ranking histórico de recaudación?`

**Ejemplo probando directo contra FastAPI con `curl`:**
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "¿Quién dirigió Avengers: Endgame y cuál fue su recaudación mundial?", "top_k": 4}'
```

### Preguntas que NO debe responder (`abstained: true`, sin alucinar)
1. **Totalmente fuera de dominio** *(abstención por umbral `min_score < 0.55`)*:
   > `¿Cuál es la receta tradicional de la cochinita pibil?`
2. **Película no indexada en las primeras 5** *(abstención por el modelo con `SIN_EVIDENCIA:`)*:
   > `¿Cuál fue el presupuesto de Titanic de 1997?`

**Ejemplo con `curl`:**
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "¿Cuál es la receta tradicional de la cochinita pibil?", "top_k": 4}'
```

---

## Endpoints de la API (`/docs`)

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/health` | Estado de la API, ChromaDB, clave configurada, modelos y conteo de documentos/chunks. |
| `POST` | `/ingest` | Ingesta una carpeta local (`folder`, `limit`, `chunk_size`, `overlap`, `max_chunks_per_doc`, `reset`, `skip_existing`) o archivos subidos (`files`). |
| `POST` | `/query` | Recibe `{ "question", "top_k", "min_score", "source" }` y devuelve `{ "answer", "citations", "abstained" }`. |
| `DELETE` | `/sources/{source}` | Elimina los chunks de un archivo específico sin reconstruir toda la colección. |

---

## Limitaciones conocidas

1. **Cuota gratuita de embeddings en Google AI (`gemini-embedding-001`):**
   * La capa gratuita limita los embeddings a ~**30,000 tokens por minuto (TPM)** y **1,000 embeddings por día**.
   * Por ello los valores por defecto son `DEFAULT_INGEST_LIMIT=5` y `MAX_CHUNKS_PER_DOC=12` (cubre Ficha técnica, Introducción, Argumento y Reparto), con `skip_existing=true`, guardado documento por documento y reintentos automáticos con `retryDelay`.
   * Para indexar más películas, aumenta progresivamente la cantidad en Streamlit (ej. 5 → 15 → 25) dejando activado **Omitir ya indexados** para no reprocesar archivos previos. Si se alcanza un `429`, lo ya indexado queda guardado en `chroma/`.
2. **Enlace rojo en Wikipedia (`data/099_wolf_warrior_2.md`):**
   * Esta película no cuenta con artículo propio en Wikipedia en español, por lo que su archivo contiene únicamente la ficha técnica extraída de la tabla principal (ranking, año, recaudaciones, presupuesto y distribuidora).
3. **Recorte opcional en artículos largos:**
   * Con `MAX_CHUNKS_PER_DOC=12` se indexan ~4,000 palabras por película; para cubrir secciones finales de artículos muy extensos (como marketing o controversias) hay que subir este valor o poner `0` (sin límite).
4. **PDFs escaneados:**
   * Si se envía un PDF por `POST /ingest` que solo contiene imágenes sin texto extraíble, será omitido con una advertencia (no incluye OCR).

