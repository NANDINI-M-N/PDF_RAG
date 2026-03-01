# PDF RAG — Ask Anything About Your Documents

A full-stack Retrieval-Augmented Generation (RAG) system that lets you upload any PDF and have a natural conversation with it. Built with a FastAPI backend, Streamlit frontend, Pinecone vector store, and dual observability through Langfuse and LangSmith. Deployed on Render as two independent microservices via Docker.

---

## Live Demo

| Service | URL |
|---------|-----|
| Backend API | https://rag-backend-o8un.onrender.com |
| API Docs | https://rag-backend-o8un.onrender.com/docs |

> Render free tier spins down after 15 minutes of inactivity. The first request may take ~30s to cold start.

---

## What It Does

Upload a PDF → it gets chunked, embedded, and stored in Pinecone. Ask questions about it in plain English. The system retrieves the most relevant chunks from the vector store and feeds them to GPT-4o-mini, which answers strictly from the document — no hallucinations, no guessing.

Every query is traced end-to-end in both Langfuse (prompt versioning + LLM tracing) and LangSmith (chain-level observability). The prompt itself lives in Langfuse and is pulled at runtime, making it editable without touching code.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Streamlit Frontend                        │
│         nandini2408/rag-frontend  (Docker → Render)              │
│   PDF Upload → Preview (iframe)   │   Chat Interface (Q&A)      │
└──────────────────────┬──────────────────────────────────────────┘
                       │  HTTPS (REST)
┌──────────────────────▼──────────────────────────────────────────┐
│                       FastAPI Backend                            │
│         nandini2408/rag-backend   (Docker → Render)              │
│                                                                  │
│   POST /ingest_pdf          POST /query_pdf                      │
│   ┌─────────────────┐       ┌──────────────────────────────┐    │
│   │ PyPDFLoader     │       │ Langfuse → Pull Prompt       │    │
│   │ TextSplitter    │       │ RunnableParallel             │    │
│   │ OpenAI Embed    │       │   ├─ Retriever (Pinecone k=4)│    │
│   │ Pinecone Upsert │       │   └─ Passthrough (question)  │    │
│   └─────────────────┘       │ PromptTemplate → GPT-4o-mini │    │
│                             │ StrOutputParser              │    │
│                             └──────────────────────────────┘    │
└──────────┬──────────────────────────┬───────────────────────────┘
           │                          │
    ┌──────▼──────┐           ┌───────▼────────┐
    │  Pinecone   │           │  Observability  │
    │  Vector DB  │           │  Langfuse        │
    │  (pdf-rag)  │           │  LangSmith       │
    └─────────────┘           └────────────────┘
```

---

## Tech Stack

| Layer | Technology | Version |
|-------|-----------|---------|
| LLM | OpenAI GPT-4o-mini | — |
| Embeddings | OpenAI text-embedding-3-small | 1536 dims |
| Vector Store | Pinecone Serverless (cosine, AWS us-east-1) | 7.3.0 |
| Orchestration | LangChain | 0.3.25 |
| Backend API | FastAPI + Uvicorn | 0.135.0 / 0.41.0 |
| Frontend | Streamlit | 1.54.0 |
| Prompt Management | Langfuse | 3.14.5 |
| Chain Observability | LangSmith | 0.3.45 |
| PDF Parsing | PyPDF | 6.7.4 |
| Containerisation | Docker (linux/amd64) | — |
| Hosting | Render (two separate web services) | — |
| Local Environment | Python 3.12, Conda (`rag_env`) | — |

---

## Project Structure

```
RAG/
├── Backend/
│   ├── main.py               # FastAPI app — all endpoints and RAG chain
│   ├── Dockerfile            # Backend container (python:3.12-slim)
│   ├── .dockerignore         # Excludes .env, notebooks, PDFs from image
│   ├── requirements.txt      # Pinned Python dependencies
│   ├── .env                  # API keys — not committed
│   ├── .env.example          # Template for environment variables
│   └── Nandini_RESUME.pdf    # Sample PDF for testing
├── Frontend/
│   ├── app.py                # Streamlit UI — upload + preview + chat
│   ├── Dockerfile            # Frontend container (python:3.12-slim)
│   ├── .dockerignore
│   └── requirements.txt      # streamlit + requests only
└── README.md
```

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET/HEAD` | `/` | Health check — Render uses HEAD for liveness probes |
| `GET` | `/about` | Stack info, version, available endpoints |
| `POST` | `/ingest_pdf` | Upload a PDF → chunk → embed → store in Pinecone |
| `POST` | `/query_pdf` | Ask a question → RAG chain → grounded answer |

### `POST /ingest_pdf`

```bash
curl -X POST https://rag-backend-o8un.onrender.com/ingest_pdf \
  -F "file=@your_document.pdf"
```

```json
{
  "message": "PDF ingested successfully.",
  "filename": "your_document.pdf",
  "pages": 3,
  "chunks": 12
}
```

### `POST /query_pdf`

```bash
curl -X POST https://rag-backend-o8un.onrender.com/query_pdf \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the main topic of this document?"}'
```

```json
{
  "question": "What is the main topic of this document?",
  "answer": "The document covers..."
}
```

---

## RAG Configuration

| Parameter | Value |
|-----------|-------|
| Chunk size | 1000 characters |
| Chunk overlap | 200 characters |
| Retrieval (k) | Top 4 chunks |
| Search type | Cosine similarity |
| LLM temperature | 0.2 |
| Pinecone index | `pdf-rag` |

---

## Local Setup

### Prerequisites

- [Conda](https://docs.conda.io/en/latest/) (Miniforge recommended)
- OpenAI API key
- Pinecone account + API key
- Langfuse account + keys
- LangSmith API key

### 1. Create the environment

```bash
conda create -n rag_env python=3.12 -y
conda activate rag_env
pip install -r Backend/requirements.txt
```

### 2. Configure environment variables

```bash
cp Backend/.env.example Backend/.env
```

Fill in `Backend/.env`:

```env
OPENAI_API_KEY=your_openai_api_key

PINECONE_API_KEY=your_pinecone_api_key

LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_HOST=https://cloud.langfuse.com

LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=lsv2_pt_...
LANGCHAIN_PROJECT=pdf-rag
```

### 3. Start the backend

```bash
cd Backend
uvicorn main:app --reload --port 8000
```

On startup, the server automatically pushes the RAG prompt to Langfuse under the name `rag-pdf-qa` with a `production` label.

### 4. Start the frontend

```bash
cd Frontend
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## Docker

Both services are containerised as `linux/amd64` images for Render.

### Backend

```bash
# Build
docker build -t rag-backend ./Backend

# Run locally
docker run --env-file Backend/.env -p 8000:8000 rag-backend

# Build & push (linux/amd64 for Render)
docker buildx build --platform linux/amd64 \
  --tag nandini2408/rag-backend:latest --push ./Backend
```

### Frontend

```bash
# Build
docker build -t rag-frontend ./Frontend

# Run locally
docker run -p 8501:8501 rag-frontend

# Build & push (linux/amd64 for Render)
docker buildx build --platform linux/amd64 \
  --tag nandini2408/rag-frontend:latest --push ./Frontend
```

### Docker Hub

| Image | Link |
|-------|------|
| Backend | `nandini2408/rag-backend:latest` |
| Frontend | `nandini2408/rag-frontend:latest` |

---

## Deploying on Render

Both services are deployed as separate **Web Services** on Render using existing Docker images.

### Backend

1. New Web Service → **Deploy an existing image**
2. Image: `nandini2408/rag-backend:latest`
3. Add the following environment variables in the Render dashboard:

```
OPENAI_API_KEY
PINECONE_API_KEY
LANGFUSE_SECRET_KEY
LANGFUSE_PUBLIC_KEY
LANGFUSE_HOST
LANGCHAIN_TRACING_V2
LANGCHAIN_API_KEY
LANGCHAIN_PROJECT
```

### Frontend

1. New Web Service → **Deploy an existing image**
2. Image: `nandini2408/rag-frontend:latest`
3. No environment variables needed — `BACKEND_URL` is baked into the image

Both containers use `${PORT:-default}` in their startup commands so Render's injected `PORT` is respected automatically.

> **Important:** Keep the Pinecone index clean. Every time a new PDF is ingested it adds vectors to the same index. Re-ingesting the same PDF without clearing the index creates duplicates that pollute retrieval results.

---

## How It Works

### Ingestion Pipeline

```
PDF File
  → PyPDFLoader                       (extract raw text per page)
  → RecursiveCharacterTextSplitter    (1000 chars, 200 overlap)
  → OpenAIEmbeddings                  (text-embedding-3-small → 1536-dim vectors)
  → PineconeVectorStore               (upsert into "pdf-rag" index)
```

### Query Pipeline

```
User Question
  → RunnableParallel
      ├── Retriever     (embed question → cosine search → top 4 chunks)
      └── Passthrough   (original question flows through unchanged)
  → Langfuse            (pull versioned prompt "rag-pdf-qa" at runtime)
  → PromptTemplate      (inject context + question)
  → ChatOpenAI          (gpt-4o-mini, temp=0.2)
  → StrOutputParser     (extract plain text)
  → Answer
```

Every query is traced to both Langfuse and LangSmith automatically via callbacks.

### Prompt Management

The system prompt lives in Langfuse — not hardcoded in the app. On every server startup a new version is pushed to Langfuse under the name `rag-pdf-qa` with a `production` label. The prompt is fetched from Langfuse at query time, meaning you can iterate on it from the Langfuse UI without redeploying.

---

## Observability

Two observability layers run simultaneously on every query:

**Langfuse** — tracks prompts, LLM inputs/outputs, latency, and token usage. The `rag-pdf-qa` prompt is versioned and labeled `production`. View traces at [cloud.langfuse.com](https://cloud.langfuse.com).

**LangSmith** — traces the full LangChain execution: retriever, prompt formatting, LLM call, and parser. Useful for debugging retrieval quality and chain logic. View traces at [smith.langchain.com](https://smith.langchain.com) under the `pdf-rag` project.

---

## Frontend UI

The Streamlit interface is split into two panels:

- **Left** — live PDF preview rendered in an embedded iframe immediately after ingestion
- **Right** — scrollable chat history with a persistent input bar pinned at the bottom

Chat history resets automatically when a new PDF is uploaded. Connection errors to the backend are surfaced with a clear message rather than a silent failure.

---

## Dependencies

**Backend**
```
fastapi==0.135.0          uvicorn==0.41.0           python-multipart==0.0.22
python-dotenv==1.2.1      langchain==0.3.25          langchain-community==0.3.25
langchain-openai==0.3.34  langchain-core==0.3.83     langchain-text-splitters==0.3.11
langchain-pinecone==0.2.13 langsmith==0.3.45         langfuse==3.14.5
openai==2.24.0            pinecone==7.3.0            pypdf==6.7.4
tiktoken==0.7.0           pydantic==2.12.5
```

**Frontend**
```
streamlit==1.54.0         requests==2.32.5
```

---

## Notes

- The Pinecone index `pdf-rag` is created automatically on first ingest if it does not exist.
- Always wipe the index before ingesting a new document to avoid stale vectors polluting retrieval.
- Answers are strictly grounded in the uploaded document — if the context is insufficient, the model says so.
- The `.env` file is never committed. Use `.env.example` as the reference template.
- Images are built for `linux/amd64` — required for Render's infrastructure even when developing on Apple Silicon (ARM64).