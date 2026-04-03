# PolicyGPT / DockTalk Assistant

Full-stack RAG application for querying company policies and uploaded PDFs through a React frontend and FastAPI backend.

## Overview

The system provides:

- User authentication with role-aware workspaces
- PDF upload and metadata storage
- Embedding generation and Chroma vector retrieval
- Policy question answering with source attribution
- Admin and HR analytics views

## Tech Stack

### Backend

- FastAPI
- SQLAlchemy
- MySQL
- LangChain
- Chroma
- Sentence Transformers
- OpenAI-compatible chat endpoint
- Supabase storage

### Frontend

- React
- React Router
- Axios
- Recharts
- React PDF
- Lucide React

## Project Structure

- `backend/` FastAPI application, auth, retrieval, storage, and database logic
- `policy-ui/` React application
- `policies/` local PDF seed documents
- `vector_db/` persisted Chroma data
- `temp_highlights/` generated highlighted source PDFs
- `temp_summaries/` temporary summary inputs

## Environment Variables

Create a local `.env` file from `.env.example` and set:

```env
OPENAI_API_KEY=
OPENAI_API_BASE=
AUTH_SECRET_KEY=policy-app-secret
EMBEDDING_MODEL_NAME=sentence-transformers/all-MiniLM-L6-v2
REACT_APP_API_URL=http://127.0.0.1:8000
```

Important:

- Supabase settings are currently defined in `backend/config.py`
- The MySQL connection is currently defined in `backend/db.py`

## Backend Setup

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
pip install fastapi uvicorn sqlalchemy pymysql python-dotenv python-multipart pydantic langchain-core langchain-openai langchain-text-splitters httpx openai
uvicorn backend.app:app --reload --host 127.0.0.1 --port 8000
```

Backend URLs:

- `http://127.0.0.1:8000/`
- `http://127.0.0.1:8000/system/health`

## Frontend Setup

From the frontend folder:

```powershell
cd policy-ui
npm install
npm start
```

Frontend URL:

- `http://localhost:3000`

## Run Order

1. Start MySQL and confirm the `policy_ai` database exists.
2. Set the backend environment variables.
3. Start the backend on port `8000`.
4. Start the frontend on port `3000`.
5. Open the app in the browser and sign in.

## Entry Points

- Backend: `uvicorn backend.app:app --reload --host 127.0.0.1 --port 8000`
- Alternate backend entry: `uvicorn main:app --reload --host 127.0.0.1 --port 8000`
- Frontend: `npm start` inside `policy-ui`

## Troubleshooting

### Frontend shows "Failed to fetch"

- Confirm the backend is running on `127.0.0.1:8000`
- Confirm `REACT_APP_API_URL` points to the backend

### Backend says language model is unavailable

- Set `OPENAI_API_KEY`
- Set `OPENAI_API_BASE`

### Retrieval returns weak or missing results

- Check `GET /system/health`
- Confirm documents are present in MySQL and `vector_db`
- Confirm source PDFs are reachable from storage

### MySQL connection fails

- Confirm MySQL is running
- Confirm `policy_ai` exists
- Check the connection settings in `backend/db.py`

## GitHub Push

If the repository is already initialized:

```powershell
git add .
git commit -m "Production ready DocTalk Assistant"
git push -u origin main
```

If starting fresh:

```powershell
git init
git add .
git commit -m "Production ready DocTalk Assistant"
git branch -M main
git remote add origin <your-repo-url>
git push -u origin main
```
