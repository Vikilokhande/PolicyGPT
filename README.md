# PolicyGPT v10

> Enterprise-grade Retrieval-Augmented Generation (RAG) engine for policy document Q&A — delivering grounded, role-scoped answers from HR, IT, Security, and Travel policies with full source attribution.

---

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| **Hybrid RAG Pipeline** | Dense vector search (Qdrant) + sparse BM25 retrieval with recursive context expansion, semantic gating, and cross-encoder reranking |
| **Role-Based Access Control** | Strict tenant isolation — employees and HR/admin users see only authorized documents |
| **Multi-Format Ingestion** | PDF upload → intelligent chunking → vector embedding with duplicate detection and lifecycle management |
| **Evaluation Engine** | Built-in scoring: BLEU, METEOR, ROUGE-L, BERTScore, semantic similarity, hallucination rate, and LLM-graded coverage |
| **Voice Assistant** | Real-time voice query interface with Whisper transcription and WebSocket streaming |
| **Streaming Responses** | Server-Sent Events (SSE) for real-time token-by-token answer delivery |
| **Analytics Dashboard** | Query activity tracking, document usage metrics, and system health monitoring |
| **Supabase Storage** | Cloud-backed document storage with local fallback for PDF serving |

---

## 🏗️ Architecture

```
┌─────────────────┐      ┌──────────────────────────────────────────────┐
│   React UI      │◄────►│  FastAPI Backend (port 8000)                │
│   (port 3000)   │      │                                              │
│                 │      │  ┌──────────┐  ┌───────────┐  ┌──────────┐  │
│  • Chat         │      │  │  Routes   │  │  RAG      │  │ Services │  │
│  • Documents    │      │  │  • query  │  │  • hybrid │  │ • eval   │  │
│  • Upload       │      │  │  • auth   │  │  • rank   │  │ • docs   │  │
│  • Analytics    │      │  │  • docs   │  │  • filter │  │ • voice  │  │
│  • Evaluation   │      │  │  • voice  │  │  • stream │  │ • store  │  │
│  • Voice        │      │  └──────────┘  └───────────┘  └──────────┘  │
└─────────────────┘      │       │              │              │        │
                         │       ▼              ▼              ▼        │
                         │  ┌─────────┐  ┌───────────┐  ┌──────────┐   │
                         │  │  MySQL   │  │  Qdrant   │  │ Supabase │   │
                         │  │  (RBAC)  │  │  (Cloud)  │  │ (Storage)│   │
                         │  └─────────┘  └───────────┘  └──────────┘   │
                         │                     │                        │
                         │              ┌──────┴──────┐                │
                         │              │  OpenRouter  │                │
                         │              │  (Gemini)    │                │
                         │              └─────────────┘                │
                         └──────────────────────────────────────────────┘
```

---

## 🛠️ Tech Stack

### Backend
- **Framework**: FastAPI (Python 3.10+)
- **Vector Database**: Qdrant Cloud
- **Relational DB**: MySQL (via PyMySQL + SQLAlchemy)
- **LLM Provider**: OpenRouter (`google/gemini-2.0-flash-001`) via OpenAI SDK
- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2` (384-dim)
- **Reranking**: Cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`)
- **Voice**: OpenAI Whisper (local transcription)
- **Storage**: Supabase Storage + local fallback

### Frontend
- **Framework**: React 19 (Create React App)
- **Styling**: TailwindCSS 3 + vanilla CSS
- **Routing**: React Router 7
- **Charts**: Recharts
- **PDF Viewer**: react-pdf
- **HTTP**: Axios

---

## 🚀 Setup

### Prerequisites

- Python 3.10+
- Node.js 18+
- MySQL 8.0+
- Git

### 1. Clone & Enter

```bash
git clone https://github.com/<your-username>/PolicyGPT-v10.git
cd PolicyGPT-v10
```

### 2. Environment Variables

Copy the example and fill in your credentials:

```bash
cp .env.example .env
```

#### Environment Variable Reference

| Variable | Description | Example |
|----------|-------------|---------|
| `OPENAI_API_KEY` | OpenRouter API key | `sk-or-v1-...` |
| `OPENAI_API_BASE` | OpenRouter base URL | `https://openrouter.ai/api/v1` |
| `LLM_MODEL` | Model identifier | `google/gemini-2.0-flash-001` |
| `AUTH_SECRET_KEY` | JWT signing secret | `your-secret-key` |
| `EMBEDDING_MODEL_NAME` | HuggingFace model | `sentence-transformers/all-MiniLM-L6-v2` |
| `DB_HOST` | MySQL host | `127.0.0.1` |
| `DB_PORT` | MySQL port | `3306` or `3307` |
| `DB_NAME` | MySQL database name | `policy_ai` |
| `DB_USER` | MySQL username | `root` |
| `DB_PASSWORD` | MySQL password | — |
| `QDRANT_URL` | Qdrant Cloud cluster URL | `https://xxxx.aws.cloud.qdrant.io` |
| `QDRANT_API_KEY` | Qdrant Cloud API key | — |
| `QDRANT_COLLECTION_NAME` | Qdrant collection | `documents` |
| `QDRANT_VECTOR_SIZE` | Embedding dimension | `384` |
| `SUPABASE_URL` | Supabase project URL | `https://xxxx.supabase.co` |
| `SUPABASE_KEY` | Supabase anon/service key | — |
| `REACT_APP_API_URL` | Backend URL for frontend | `http://127.0.0.1:8000` |

### 3. Backend Setup

```bash
# Create virtual environment
python -m venv .venv

# Activate (Windows)
.venv\Scripts\activate

# Activate (macOS/Linux)
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 4. Database Setup

Create the MySQL database:

```sql
CREATE DATABASE policy_ai CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
```

> Tables are auto-created on first backend startup.

### 5. Qdrant Cloud Setup

1. Create a free cluster at [cloud.qdrant.io](https://cloud.qdrant.io)
2. Copy the **Cluster URL** and **API Key** into your `.env`
3. Set `QDRANT_COLLECTION_NAME=documents`
4. The collection is auto-created on first document upload

### 6. Supabase Setup

1. Create a project at [supabase.com](https://supabase.com)
2. Create a storage bucket named `policy-documents`
3. Set bucket to **public** or configure RLS policies
4. Copy **Project URL** and **anon key** into your `.env`

### 7. OpenRouter Setup

1. Sign up at [openrouter.ai](https://openrouter.ai)
2. Generate an API key
3. Set `OPENAI_API_KEY` to your OpenRouter key
4. Set `OPENAI_API_BASE=https://openrouter.ai/api/v1`

---

## ▶️ Running the Application

### Start Backend

```bash
python -m uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload
```

Backend will be available at `http://localhost:8000`

### Start Frontend

```bash
cd policy-ui
npm install
npm start
```

Frontend will be available at `http://localhost:3000`

---

## 🩺 Health Check

Verify the system is running:

```bash
curl http://localhost:8000/health
```

Expected response:

```json
{
  "status": "healthy",
  "database": "connected",
  "qdrant": "connected",
  "embedding_model": "loaded"
}
```

---

## 🧪 Testing

### Run the full test suite

```bash
python -m pytest tests/ -v
```

### Run specific test categories

```bash
# RAG quality controls
python -m pytest tests/test_rag_quality_controls.py -v

# Evaluation pipeline
python -m pytest tests/test_evaluate_route.py -v

# Auth & RBAC
python -m pytest tests/test_auth_boundaries.py -v

# Retrieval pipeline
python -m pytest tests/test_hybrid_retrieval.py tests/test_ranking_pipeline.py -v
```

### Ragas Evaluation Suite

```bash
cd tests/ragas
pip install -r requirements.txt
python -m pytest test_rag_eval.py -v -m ragas
```

---

## 📁 Project Structure

```
PolicyGPT-v10/
├── backend/
│   ├── app.py                  # FastAPI application entry point
│   ├── config.py               # Configuration & settings
│   ├── db.py                   # Database connection & models
│   ├── models.py               # Pydantic schemas
│   ├── pdf_utils.py            # PDF processing utilities
│   ├── core/                   # Core business logic
│   │   ├── document_indexing.py
│   │   ├── document_lifecycle.py
│   │   ├── indexing_queue.py
│   │   ├── system_runtime.py
│   │   └── ...
│   ├── rag/                    # RAG pipeline
│   │   ├── hybrid_retrieval.py
│   │   ├── rag_retrieval_flow.py
│   │   ├── ranking_entries.py
│   │   ├── reranking.py
│   │   ├── vector_adapter.py
│   │   └── ...
│   ├── routes/                 # API routes
│   │   ├── auth.py
│   │   ├── query_handlers.py
│   │   ├── documents.py
│   │   ├── evaluate.py
│   │   └── ...
│   ├── services/               # Business services
│   │   ├── document_service.py
│   │   ├── rag_evaluator.py
│   │   ├── supabase_storage.py
│   │   └── ...
│   ├── docs/                   # Internal documentation
│   ├── sql/                    # SQL scripts
│   └── tools/                  # Utility tools
├── policy-ui/                  # React frontend
│   ├── src/
│   │   ├── chat/               # Chat interface
│   │   ├── documents/          # Document management
│   │   ├── evaluation/         # Evaluation dashboard
│   │   ├── voice/              # Voice assistant
│   │   ├── admin/              # Admin panel
│   │   └── ...
│   └── public/
├── tests/                      # Test suite
│   ├── ragas/                  # Ragas evaluation tests
│   └── test_*.py
├── policies/                   # Source PDF documents
├── .env.example                # Environment template
├── main.py                     # Root entry point
├── pytest.ini                  # Pytest configuration
├── requirements.txt            # Python dependencies
└── README.md
```

---

## 🔧 Troubleshooting

### Backend won't start

| Symptom | Solution |
|---------|----------|
| `ModuleNotFoundError` | Activate venv: `.venv\Scripts\activate`, then `pip install -r requirements.txt` |
| MySQL connection refused | Verify MySQL is running and `DB_PORT` matches your server |
| Qdrant timeout | Check `QDRANT_URL` is correct and cluster is active |
| `OPENAI_API_KEY` error | Verify your OpenRouter API key is valid |

### Frontend won't start

| Symptom | Solution |
|---------|----------|
| `npm start` fails | Run `npm install` first |
| API calls fail | Ensure backend is running on port 8000 |
| CORS errors | Backend CORS is configured for `localhost:3000` by default |

### Common Issues

- **Slow first query**: The embedding model (`all-MiniLM-L6-v2`) loads on first query. Subsequent queries are fast.
- **BM25 index rebuild**: The BM25 index rebuilds on startup if the cache file is missing. This is normal.
- **PDF preview not loading**: Ensure Supabase storage bucket is configured and accessible. The system falls back to local file serving.
- **Voice not working**: Whisper model downloads on first use (~140MB). Ensure `ffmpeg` is installed on your system.

---

## 📄 License

This project is proprietary. All rights reserved.
