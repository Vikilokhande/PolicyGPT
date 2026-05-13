import logging
from types import SimpleNamespace

from backend.rag.hybrid_retrieval import fuse_retrieval_candidates, score_bm25_candidates
from backend.rag.logging_utils import log_pipeline_trace
from backend.rag.ranking_entries import candidate_similarity_payload
from backend.rag.rag_documents import response_headers, sources_payload
from backend.rag.rag_retrieval_flow import _fallback_context_entry
from backend.rag.reranking import post_retrieval_rank_entries
from backend.routes.query_answers import structured_sources_for_answer
from backend.routes.query_support import format_context_for_llm


def _doc(text: str, *, document_id: str, page: int, chunk_id: str, source_name: str):
    return SimpleNamespace(
        page_content=text,
        metadata={
            "document_id": document_id,
            "page": page,
            "chunk_id": chunk_id,
            "source_name": source_name,
            "source": source_name,
        },
    )


def test_format_context_for_llm_sorts_by_final_score():
    low_score_doc = _doc(
        "Managers should submit leave summaries each month.",
        document_id="doc-low",
        page=2,
        chunk_id="low-1",
        source_name="Leave Procedure",
    )
    low_score_doc.metadata["final_score"] = 0.31
    high_score_doc = _doc(
        "Employees may carry forward up to 90 days of privilege leave.",
        document_id="doc-high",
        page=4,
        chunk_id="high-1",
        source_name="Leave Policy",
    )
    high_score_doc.metadata["final_score"] = 0.92

    context = format_context_for_llm([low_score_doc, high_score_doc])

    assert "[Source 1: Leave Policy - Page 5]" in context
    assert "[Source 2: Leave Procedure - Page 3]" in context
    assert context.index("[Source 1: Leave Policy - Page 5]") < context.index("[Source 2: Leave Procedure - Page 3]")


def test_hybrid_fusion_caps_bm25_only_seed_score():
    lexical_doc = _doc(
        "Employees are entitled to 12 days of casual leave per year under the leave policy.",
        document_id="doc-lexical",
        page=0,
        chunk_id="lex-1",
        source_name="Leave Policy",
    )

    lexical_candidates = score_bm25_candidates(
        "How many casual leave days are allowed?",
        [lexical_doc],
        limit=5,
    )
    fused = fuse_retrieval_candidates(
        "How many casual leave days are allowed?",
        [],
        lexical_candidates,
        limit=5,
    )

    assert fused
    assert fused[0][1] <= 0.65
    assert fused[0][0].metadata.get("hybrid_seed_score", 1.0) <= 0.65


def test_reranking_recomputes_title_boost_and_uses_vector_similarity_fallback():
    titled_doc = _doc(
        "Privilege leave carry forward requires manager approval.",
        document_id="doc-carry",
        page=1,
        chunk_id="carry-1",
        source_name="Privilege Leave Carry Forward Policy",
    )

    ranked_entries = post_retrieval_rank_entries(
        "What is the carry forward rule for privilege leave?",
        [
            {
                "document": titled_doc,
                "raw_score": 0.12,
                "vector_similarity": 0.63,
                "keyword_score": 0.0,
                "title_boost": 0.0,
                "combined_relevance": 0.2,
                "final_score": 0.2,
            }
        ],
        model=None,
    )

    assert len(ranked_entries) == 1
    assert ranked_entries[0]["cross_encoder_score"] == 0.63
    assert ranked_entries[0]["title_boost"] > 0.0
    assert ranked_entries[0]["diversity_score"] is None


def test_log_pipeline_trace_emits_trace_at_debug_only(caplog):
    with caplog.at_level(logging.DEBUG, logger="backend.core.rag"):
        log_pipeline_trace(stage="test", input_count=1, output_count=1)

    info_messages = [record.message for record in caplog.records if record.levelno == logging.INFO]
    debug_messages = [record.message for record in caplog.records if record.levelno == logging.DEBUG]

    assert any("PIPELINE_STAGE" in message for message in info_messages)
    assert not any("PIPELINE_TRACE" in message for message in info_messages)
    assert any("PIPELINE_TRACE" in message for message in debug_messages)


def test_candidate_similarity_payload_handles_fallback_context_entries():
    doc = _doc(
        "Attachments with potentially malicious file types are blocked by ITD.",
        document_id="doc-security",
        page=0,
        chunk_id="security-1",
        source_name="Security Policy",
    )

    fallback_entry = _fallback_context_entry(doc, raw_score=None)
    payload = candidate_similarity_payload([fallback_entry], limit=5)

    assert len(payload) == 1
    assert payload[0]["document_id"] == "doc-security"
    assert payload[0]["lexical_score"] == 0
    assert payload[0]["vector_similarity"] >= 0.0


def test_sources_payload_and_headers_include_document_file_fallback():
    doc = _doc(
        "Employees must protect confidential data and follow the privacy standard.",
        document_id="226",
        page=0,
        chunk_id="privacy-1",
        source_name="company_policy_detailed_4.pdf",
    )
    doc.metadata["source_url"] = "https://files.example/policies/company_policy_detailed_4.pdf"

    sources = sources_payload([doc], db=None)

    assert len(sources) == 1
    assert sources[0]["document_id"] == "226"
    assert sources[0]["file_url"] == "/documents/226/file"
    assert str(sources[0]["source_link"]).endswith(".pdf")

    headers = response_headers(
        {
            "document_name": "company_policy_detailed_4.pdf",
            "document_id": "226",
            "page_number": 1,
            "highlighted_pdf_path": "",
            "highlight_boxes": [],
            "source_link": "https://files.example/policies/company_policy_detailed_4.pdf",
        },
        sources,
    )

    assert headers["X-Document-Id"] == "226"


def test_structured_sources_for_answer_include_document_id_and_file_url():
    doc = _doc(
        "Employees should protect data privacy by following approved handling rules.",
        document_id="226",
        page=0,
        chunk_id="privacy-2",
        source_name="company_policy_detailed_4.pdf",
    )
    doc.metadata["source_url"] = "https://files.example/policies/company_policy_detailed_4.pdf"

    sources = structured_sources_for_answer(
        [doc],
        "Employees should protect data privacy by following approved handling rules.",
    )

    assert len(sources) == 1
    assert sources[0]["document_name"] == "company_policy_detailed_4.pdf"
    assert sources[0]["document_id"] == "226"
    assert sources[0]["file_url"] == "/documents/226/file"
