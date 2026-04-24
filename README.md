# PolicyGPT

PolicyGPT is an advanced enterprise RAG (Retrieval-Augmented Generation) application designed specifically for answering HR, IT, Travel, and Security policy questions accurately with complete contextual grounding.

## Features

- **Advanced Retrieval Pipeline**: Implements hybrid search, recursive context expansion, semantic gating, and strict cross-encoder reranking to ensure precise document retrieval.
- **Role-Based Access Control**: Ensures tenants (employees vs HR/admin) only access the documents they are authorized to see with strict isolation.
- **Robust Evaluation Engine**: Includes an evaluation endpoint to score the pipeline outputs on semantic similarity, factual correctness, hallucination rate, and answer coverage using BLEU, METEOR, ROUGE-L, BERTScore, and LLM-based grading. 
- **Voice Support**: Integrated components for realtime voice assistant interface.
- **OpenRouter Integrated**: Seamlessly integrated with OpenRouter to leverage `google/gemini-2.5-flash` for high-quality, grounded generations while side-stepping single-provider limitations.

## Tech Stack

### Backend
- **Framework**: FastAPI (Python)
- **Vector Database**: Qdrant (Cloud)
- **Relational DB**: MySQL 
- **LLM / Generation**: OpenRouter (`google/gemini-2.5-flash`) via `openai` SDK
- **RAG & Embeddings**: Sentence-transformers (`all-MiniLM-L6-v2`), Cross-encoder reranking, LangChain

### Frontend
- **Framework**: React.js
- **Styling**: Vanilla CSS / modern UI aesthetics
- **Routing**: React Router

## Setup API Keys

Create a `.env` file in the root with the following variables:

```env
OPENAI_API_KEY=your_openrouter_api_key_here
OPENAI_API_BASE=https://openrouter.ai/api/v1
DB_HOST=127.0.0.1
DB_PORT=3307
DB_NAME=policy_ai
DB_USER=root
DB_PASSWORD=your_password
QDRANT_URL=your_qdrant_url
QDRANT_API_KEY=your_qdrant_key
QDRANT_COLLECTION_NAME=documents
```

## Running the Application

### Backend
```cmd
# Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Start FastAPI Server
python -m uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload
```

### Frontend
```cmd
cd policy-ui
npm install
npm start
```

## Testing & Evaluation
Test the RAG evaluation metrics (Coverage, BLEU, ROUGE-L, F1):
```cmd
python -m pytest tests/test_rag_evaluator.py tests/test_evaluate_route.py tests/test_rag_quality_controls.py -v
```
