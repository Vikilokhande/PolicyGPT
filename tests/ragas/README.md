# PolicyGPT — Ragas Evaluation Test Suite

Production-grade RAG quality evaluation for the PolicyGPT pipeline, powered
by the [Ragas](https://docs.ragas.io/) framework.

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r tests/ragas/requirements.txt
```

### 2. Configure Environment

Copy the example environment file and fill in your credentials:

```bash
cp tests/ragas/.env.example .env
# Then edit .env with your actual values
```

**Required variables** (add to your project-root `.env`):

| Variable | Description |
|---|---|
| `OPENAI_API_KEY` | OpenRouter API key |
| `OPENAI_API_BASE` | `https://openrouter.ai/api/v1` |
| `LLM_MODEL` | LLM model name (default: `openai/gpt-4o-mini`) |
| `EMBEDDING_MODEL_NAME` | HuggingFace model (default: `sentence-transformers/all-MiniLM-L6-v2`) |
| `POLICYGPT_API_URL` | Backend URL (default: `http://localhost:8000`) |
| `RAGAS_EMPLOYEE_USERNAME` | Employee-role test user username |
| `RAGAS_EMPLOYEE_PASSWORD` | Employee-role test user password |
| `RAGAS_MANAGEMENT_USERNAME` | Management-role test user username |
| `RAGAS_MANAGEMENT_PASSWORD` | Management-role test user password |

### 3. Generate Synthetic Dataset (run once)

Place your policy PDFs in the `uploads/` directory, then:

```bash
python -m tests.ragas.generate_dataset
```

This reads every PDF, calls the Ragas TestsetGenerator via OpenRouter, and
writes **15 test cases** to `tests/ragas/dataset.json`.

> **Note:** If you skip this step the test suite falls back to 5 hardcoded
> policy-domain questions.

### 4. Run All Tests

Make sure your PolicyGPT backend is running (`uvicorn backend.app:app`), then:

```bash
pytest tests/ragas/ -v
```

### 5. Run Only Fast Tests (skip LLM-heavy tests)

```bash
pytest tests/ragas/ -v -m "not slow"
```

### 6. Run Only RBAC Tests

```bash
pytest tests/ragas/ -v -m rbac
```

### 7. Run Only Retrieval Quality Tests

```bash
pytest tests/ragas/ -v -m retrieval
```

---

## File Structure

```
tests/ragas/
├── __init__.py              # Package init
├── conftest.py              # Session-scoped fixtures (tokens, LLM, embeddings)
├── dataset.py               # Test-case loader with JSON + fallback
├── generate_dataset.py      # Synthetic QA pair generator
├── pipeline.py              # HTTP helpers (login, ask) with retry logic
├── save_results.py          # CSV, HTML, and terminal result reporting
├── test_rag_eval.py         # All test classes (4 classes, 10 tests)
├── requirements.txt         # Additional pip dependencies
├── .env.example             # Environment variable template
├── README.md                # This file
└── results/                 # Auto-created: timestamped CSV & HTML reports
```

---

## Test Classes

| Class | Tests | Markers | Description |
|---|---|---|---|
| `TestEmployeeRAG` | 3 | `ragas` | Full Ragas eval, non-empty answers, sources present |
| `TestManagementRAG` | 2 | `ragas`, `slow` | Same thresholds + broader context check |
| `TestRBACIsolation` | 2 | `ragas`, `rbac` | Employee blocked from restricted docs, management sees them |
| `TestRetrievalQuality` | 3 | `ragas`, `retrieval` | Per-question faithfulness, non-empty contexts, latency |

---

## Understanding Ragas Metrics

### Faithfulness (threshold: ≥ 0.75)

Measures how factually consistent the generated answer is with the retrieved
context.  A low faithfulness score means the model is **hallucinating** — it
is generating claims that cannot be traced back to the source documents.

**How to improve:** Tighten the grounding logic in the answer-generation
pipeline; increase `MIN_VECTOR_RESULTS_TO_KEEP`; or use a more capable LLM.

### Answer Relevancy (threshold: ≥ 0.75)

Measures how relevant the answer is to the asked question.  A low score
means the model is returning tangentially related or generic content instead
of directly addressing the query.

**How to improve:** Refine the retrieval query expansion; tune the prompt
template to instruct the LLM to answer specifically.

### Context Recall (threshold: ≥ 0.60)

Measures how much of the ground-truth answer can be attributed to the
retrieved contexts.  Low recall means the retrieval pipeline is **missing
relevant documents** that contain the answer.

**How to improve:** Increase `top_k`; improve chunk overlap; switch to
hybrid (semantic + keyword) retrieval; adjust RBAC filters to not
over-restrict.

### Context Precision (threshold: ≥ 0.70)

Measures how many of the retrieved contexts are actually relevant to the
question.  Low precision means the retrieval is returning too much **noise**
— irrelevant chunks that dilute the context window.

**How to improve:** Increase the reranker score threshold; reduce `top_k`;
add better metadata filtering.

---

## Tuning Thresholds

The default thresholds are intentionally **conservative** for a first
deployment.  As you improve the pipeline, raise them:

```python
# In test_rag_eval.py
THRESHOLDS = {
    "faithfulness": 0.85,        # raise after prompt improvements
    "answer_relevancy": 0.85,    # raise after query expansion tuning
    "context_recall": 0.75,      # raise after retrieval improvements
    "context_precision": 0.80,   # raise after reranker tuning
}
```

**Recommended progression:**
1. Start with the defaults and get all tests green.
2. After each pipeline improvement, run the suite and raise the bar.
3. Target ≥ 0.85 across all metrics for a mature production system.

---

## Reports

After running `test_ragas_scores` tests, results are automatically saved to:

- `tests/ragas/results/ragas_eval_YYYYMMDD_HHMMSS.csv` — machine-readable
- `tests/ragas/results/ragas_eval_YYYYMMDD_HHMMSS.html` — visual report
- Terminal output — colour-coded summary (green = pass, red = fail)

---

## Troubleshooting

| Problem | Solution |
|---|---|
| `RAGAS_EMPLOYEE_USERNAME not set` | Add credentials to `.env` |
| `All 3 attempts failed` | Ensure the backend is running on `http://localhost:8000` |
| `Ragas TestsetGenerator unavailable` | The installed Ragas version may have changed its API; the fallback LLM generator will be used |
| `Empty answer for question` | Check that the backend has indexed policy documents |
| Tests hang indefinitely | Set `POLICYGPT_API_URL` correctly; check firewall / proxy |
