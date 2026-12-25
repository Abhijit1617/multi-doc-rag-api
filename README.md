# Multi-Document RAG Q&A API

A production-style **Retrieval-Augmented Generation (RAG)** REST API built with **FastAPI**, **FAISS**, **SentenceTransformers**, and **Groq LLMs**. Upload PDF, TXT, CSV, or DOCX files and query them with grounded, source-attributed answers.

## Architecture

1. **Document Ingestion (`app/data_loader.py`):** Loads `.pdf`, `.txt`, `.csv`, and `.docx` files and attaches source metadata.
2. **Chunking & Embeddings (`app/embedding.py`):** Splits documents using `RecursiveCharacterTextSplitter` and encodes chunks with `all-MiniLM-L6-v2`.
3. **Vector Search (`app/vectorstore.py`):** Stores and queries dense vectors in a persistent `FAISS` (`IndexFlatL2`) index.
4. **LLM Generation (`app/rag_engine.py`):** Retrieves top-k matching chunks and generates grounded answers via Groq (`llama-3.1-8b-instant`).
5. **REST API (`app/main.py`):** Exposes FastAPI endpoints with automatic OpenAPI/Swagger documentation at `/docs`.

## Tech Stack

- **Backend:** Python, FastAPI, Uvicorn, Pydantic
- **RAG & NLP:** LangChain, SentenceTransformers (`all-MiniLM-L6-v2`), FAISS, Groq API
- **Containerization & Testing:** Docker, Pytest

## Quick Start (Local)

```bash
# 1. Create and activate virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables
cp .env.example .env
# Edit .env and add your GROQ_API_KEY

# 4. Run the API server
uvicorn app.main:app --reload
```

Open Swagger UI in your browser: `http://127.0.0.1:8000/docs`

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service health check |
| `GET` | `/documents` | List indexed files and total vector chunks |
| `POST` | `/upload` | Upload and index a PDF, TXT, CSV, or DOCX file |
| `POST` | `/ask` | Ask a question and get an answer with source snippets |

### Example Request (`POST /ask`)

```bash
curl -X POST "http://127.0.0.1:8000/ask" \
  -H "Content-Type: application/json" \
  -d '{"query": "How does a RAG pipeline work?", "top_k": 3}'
```

## Run with Docker

```bash
docker build -t multi-doc-rag-api .
docker run -p 8000:8000 --env-file .env multi-doc-rag-api
```

## Run Tests

```bash
pytest
```

## Author

**Abhijit R. Zade**
