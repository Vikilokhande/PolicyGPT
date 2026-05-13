from concurrent.futures import TimeoutError as FuturesTimeoutError

from langchain_core.documents import Document

from backend.rag import retrieval_tiers


class _TimeoutFuture:
    def __init__(self):
        self.cancel_called = False

    def result(self, timeout=None):
        raise FuturesTimeoutError()

    def cancel(self):
        self.cancel_called = True
        return True


class _FakeExecutor:
    def __init__(self, future):
        self.future = future

    def submit(self, callback, *args, **kwargs):
        return self.future


class _SequenceExecutor:
    def __init__(self, futures):
        self.futures = list(futures)

    def submit(self, callback, *args, **kwargs):
        if not self.futures:
            raise AssertionError("No queued future available for submit()")
        return self.futures.pop(0)


class _ReadyFuture:
    def __init__(self, value):
        self.value = value

    def result(self, timeout=None):
        return self.value

    def cancel(self):
        return False


def test_vector_tier_candidates_retries_lexical_sync_after_timeout(monkeypatch):
    timed_out_future = _TimeoutFuture()
    retry_future = _ReadyFuture([])
    vector_doc = Document(
        page_content="General leave overview without the carry forward rule.",
        metadata={"document_id": "doc-vector", "source_name": "Leave Policy", "chunk_id": "vec-1"},
    )
    lexical_doc = Document(
        page_content="Privilege leave may be carried forward provided the balance does not exceed 90 days.",
        metadata={"document_id": "doc-lexical", "source_name": "Leave Policy", "chunk_id": "lex-1"},
    )
    retry_future.value = [(lexical_doc, None)]

    monkeypatch.setattr(
        retrieval_tiers.config,
        "QUERY_TIMEOUT_EXECUTOR",
        _SequenceExecutor([timed_out_future, retry_future]),
    )
    monkeypatch.setattr(retrieval_tiers.config, "LEXICAL_FALLBACK_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr(retrieval_tiers.config, "HYBRID_LEXICAL_LIMIT", 8)
    monkeypatch.setattr(retrieval_tiers.config, "RETRIEVAL_FALLBACK_TOP_K", 5)
    monkeypatch.setattr(retrieval_tiers.config, "TOP_K_CANDIDATES", 5)
    monkeypatch.setattr(retrieval_tiers.config, "HYBRID_MIN_STRONG_RESULTS", 2)
    monkeypatch.setattr(retrieval_tiers.config, "MIN_VECTOR_SIMILARITY", 0.45)

    monkeypatch.setattr(retrieval_tiers, "tier_filter_payload", lambda *args, **kwargs: {"tenant_id": "default"})
    monkeypatch.setattr(retrieval_tiers, "get_retrieval_vector_db", lambda: object())
    monkeypatch.setattr(retrieval_tiers, "_run_with_timeout", lambda *args, **kwargs: [(vector_doc, 0.05)])
    monkeypatch.setattr(retrieval_tiers, "tier_matches_chunk", lambda *args, **kwargs: True)
    monkeypatch.setattr(retrieval_tiers, "raw_score_relevance", lambda score: 0.05)
    monkeypatch.setattr(retrieval_tiers, "build_retry_queries", lambda question: [])
    monkeypatch.setattr(
        retrieval_tiers,
        "retrieve_bm25_candidates",
        lambda *args, **kwargs: [(lexical_doc, None)],
    )
    monkeypatch.setattr(
        retrieval_tiers,
        "fuse_retrieval_candidates",
        lambda question, filtered_candidates, lexical_candidates, limit=None: list(lexical_candidates or filtered_candidates),
    )
    monkeypatch.setattr(
        retrieval_tiers,
        "scored_candidate_entries",
        lambda question, candidates, strict_scope=False: [
            {
                "document": doc,
                "raw_score": score,
                "vector_similarity": 0.0 if score is None else 0.2,
                "keyword_score": 0.9 if score is None else 0.1,
                "similarity": 0.91 if score is None else 0.2,
                "score": 0.91 if score is None else 0.2,
                "final_score": 0.91 if score is None else 0.2,
                "lexical_score": 10 if score is None else 0,
                "title_boost": 0.05,
                "retrieval_channels": ("bm25",) if score is None else ("vector",),
            }
            for doc, score in candidates
        ],
    )

    results = retrieval_tiers.vector_tier_candidates(
        "What is the maximum number of privilege leave days that can be carried forward?",
        "company",
        "employee",
        "company",
        "",
        "7",
        "default",
    )

    assert timed_out_future.cancel_called is True
    assert len(results) == 1
    assert results[0][0].metadata["chunk_id"] == "lex-1"


def test_vector_tier_candidates_abandons_sync_retry_after_second_timeout(monkeypatch):
    initial_timeout = _TimeoutFuture()
    retry_timeout = _TimeoutFuture()

    monkeypatch.setattr(
        retrieval_tiers.config,
        "QUERY_TIMEOUT_EXECUTOR",
        _SequenceExecutor([initial_timeout, retry_timeout]),
    )
    monkeypatch.setattr(retrieval_tiers.config, "LEXICAL_FALLBACK_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr(retrieval_tiers.config, "HYBRID_LEXICAL_LIMIT", 8)
    monkeypatch.setattr(retrieval_tiers.config, "RETRIEVAL_FALLBACK_TOP_K", 5)
    monkeypatch.setattr(retrieval_tiers.config, "TOP_K_CANDIDATES", 5)
    monkeypatch.setattr(retrieval_tiers.config, "HYBRID_MIN_STRONG_RESULTS", 2)
    monkeypatch.setattr(retrieval_tiers.config, "MIN_VECTOR_SIMILARITY", 0.45)

    monkeypatch.setattr(retrieval_tiers, "tier_filter_payload", lambda *args, **kwargs: {"tenant_id": "default"})
    monkeypatch.setattr(retrieval_tiers, "get_retrieval_vector_db", lambda: object())
    monkeypatch.setattr(retrieval_tiers, "_run_with_timeout", lambda *args, **kwargs: [])
    monkeypatch.setattr(retrieval_tiers, "tier_matches_chunk", lambda *args, **kwargs: True)
    monkeypatch.setattr(retrieval_tiers, "raw_score_relevance", lambda score: float(score or 0.0))
    monkeypatch.setattr(retrieval_tiers, "build_retry_queries", lambda question: [])
    monkeypatch.setattr(retrieval_tiers, "retrieve_bm25_candidates", lambda *args, **kwargs: [])
    monkeypatch.setattr(retrieval_tiers, "fuse_retrieval_candidates", lambda *args, **kwargs: [])
    monkeypatch.setattr(retrieval_tiers, "scored_candidate_entries", lambda *args, **kwargs: [])

    results = retrieval_tiers.vector_tier_candidates(
        "What is the maximum number of privilege leave days that can be carried forward?",
        "company",
        "employee",
        "company",
        "",
        "7",
        "default",
    )

    assert initial_timeout.cancel_called is True
    assert retry_timeout.cancel_called is True
    assert results == []


def test_vector_tier_candidates_restores_original_vector_results_after_soft_filter_drop(monkeypatch):
    raw_doc_a = Document(
        page_content="Privilege leave may be carried forward up to 90 days.",
        metadata={"document_id": "doc-a", "source_name": "Leave Policy", "chunk_id": "vec-1"},
    )
    raw_doc_b = Document(
        page_content="Leave applications require manager approval in the HR system.",
        metadata={"document_id": "doc-b", "source_name": "Leave Policy", "chunk_id": "vec-2"},
    )

    monkeypatch.setattr(retrieval_tiers.config, "QUERY_TIMEOUT_EXECUTOR", _FakeExecutor(_ReadyFuture([])))
    monkeypatch.setattr(retrieval_tiers.config, "LEXICAL_FALLBACK_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr(retrieval_tiers.config, "MAX_VECTOR_RESULTS_TO_KEEP", 5)
    monkeypatch.setattr(retrieval_tiers.config, "TOP_K_CANDIDATES", 5)

    monkeypatch.setattr(retrieval_tiers, "tier_filter_payload", lambda *args, **kwargs: {"tenant_id": "default"})
    monkeypatch.setattr(retrieval_tiers, "get_retrieval_vector_db", lambda: object())
    monkeypatch.setattr(retrieval_tiers, "_run_with_timeout", lambda *args, **kwargs: [(raw_doc_a, 0.61), (raw_doc_b, 0.57)])
    monkeypatch.setattr(retrieval_tiers, "tier_matches_chunk", lambda *args, **kwargs: False)
    monkeypatch.setattr(retrieval_tiers, "raw_score_relevance", lambda score: float(score or 0.0))
    monkeypatch.setattr(retrieval_tiers, "retrieve_bm25_candidates", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        retrieval_tiers,
        "fuse_retrieval_candidates",
        lambda question, filtered_candidates, lexical_candidates, limit=None: list(filtered_candidates or lexical_candidates),
    )
    monkeypatch.setattr(
        retrieval_tiers,
        "scored_candidate_entries",
        lambda question, candidates, strict_scope=False: [
            {
                "document": doc,
                "raw_score": score,
                "vector_similarity": float(score or 0.0),
                "keyword_score": 0.4,
                "similarity": float(score or 0.0),
                "score": float(score or 0.0),
                "final_score": float(score or 0.0),
                "lexical_score": 0,
                "title_boost": 0.05,
                "retrieval_channels": ("vector",),
            }
            for doc, score in candidates
        ],
    )

    results = retrieval_tiers.vector_tier_candidates(
        "What is the privilege leave carry forward limit?",
        "company",
        "employee",
        "company",
        "",
        "7",
        "default",
    )

    assert [document.metadata["chunk_id"] for document, _score in results] == ["vec-1", "vec-2"]
