"""
Pipeline diagnosis script: Tests 5 questions end-to-end through the RAG pipeline.
"""
import json
import os
import sys
import time

os.environ["PYTHONIOENCODING"] = "utf-8"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, ".")

from backend.rag.rag_retrieval_flow import retrieve_documents
from backend.rag.context_compression import compress_context_for_question
from backend.rag.rag_prompts import format_answer_prompt, SYSTEM_PROMPT
from backend.rag.query_processing import build_query_profile
from backend.rag.normalization import normalize_role
from backend.rag.vector_store import get_vector_db, vector_collection_count
from backend.rag import config as rag_config

QUESTIONS = [
    "What happens if all leave balances are exhausted?",
    "What should employees do before taking leave?",
    "What is the maximum number of privilege leave days that can be carried forward?",
    "What happens to unused casual or sick leave?",
]

TEST_ROLE = "employee"
TEST_SCOPE = "company"
TEST_USER_ID = "1"

print("=" * 100)
print("RAG PIPELINE DIAGNOSIS")
print("=" * 100)

# Pre-check: vector DB status
print(f"\n[PRE-CHECK] Vector DB:")
try:
    count = vector_collection_count()
    print(f"  Collection count: {count}")
except Exception as e:
    print(f"  ERROR: {e}")

# Check config thresholds
print(f"\n[CONFIG] Key thresholds:")
print(f"  MIN_CANDIDATE_SIMILARITY: {rag_config.MIN_CANDIDATE_SIMILARITY}")
print(f"  MIN_SEMANTIC_RELEVANCE: {rag_config.MIN_SEMANTIC_RELEVANCE}")
print(f"  USER_TIER_SIMILARITY_THRESHOLD: {rag_config.USER_TIER_SIMILARITY_THRESHOLD}")
print(f"  TOP_K_RESULTS: {rag_config.TOP_K_RESULTS}")
print(f"  TOP_K_CANDIDATES: {rag_config.TOP_K_CANDIDATES}")
print(f"  MIN_VECTOR_RESULTS_TO_KEEP: {rag_config.MIN_VECTOR_RESULTS_TO_KEEP}")
print(f"  FINAL_CONTEXT_CHUNKS: {rag_config.FINAL_CONTEXT_CHUNKS}")
print(f"  MIN_DIVERSE_CHUNKS: {rag_config.MIN_DIVERSE_CHUNKS}")
print(f"  CONTEXT_MAX_PROMPT_TOKENS: {rag_config.CONTEXT_MAX_PROMPT_TOKENS}")
try:
    print(f"  DOCUMENT_SCOPE_HINT_SIMILARITY_THRESHOLD: {rag_config.DOCUMENT_SCOPE_HINT_SIMILARITY_THRESHOLD}")
except:
    pass

for idx, question in enumerate(QUESTIONS, 1):
    print(f"\n{'='*100}")
    print(f"QUESTION {idx}: {question}")
    print(f"{'='*100}")

    # Stage 1: Query Profile
    profile = build_query_profile(question)
    print(f"\n[1] QUERY PROFILE:")
    print(f"    normalized_question: {profile.get('normalized_question', 'N/A')}")
    print(f"    query_terms: {profile.get('query_terms', [])}")
    print(f"    specific_focus_terms: {profile.get('specific_focus_terms', [])}")
    print(f"    grounding_query_terms: {profile.get('grounding_query_terms', [])}")
    print(f"    required_policy_domains: {profile.get('required_policy_domains', [])}")

    # Stage 2: Retrieval
    print(f"\n[2] RETRIEVAL:")
    try:
        docs, diagnostics = retrieve_documents(
            question,
            TEST_ROLE,
            scope=TEST_SCOPE,
            user_id=TEST_USER_ID,
            include_diagnostics=True,
        )
        print(f"    Retrieved chunks: {len(docs)}")
        print(f"    score_gate_decision: {diagnostics.get('score_gate_decision')}")
        print(f"    best_combined_score: {diagnostics.get('best_combined_score')}")
        print(f"    cacheable: {diagnostics.get('cacheable')}")
        print(f"    cache_skip_reason: {diagnostics.get('cache_skip_reason')}")
        print(f"    vector_search_called: {diagnostics.get('vector_search_called')}")

        if not docs:
            print(f"    >> FAILURE: No documents retrieved!")
            print(f"    >> Root cause: Retrieval returned 0 chunks despite vector_search_called={diagnostics.get('vector_search_called')}")
            
            # Try raw vector search to see if vectors exist
            from backend.rag.retrieval import vector_tier_candidates
            raw = list(vector_tier_candidates(question, "company", TEST_ROLE, TEST_SCOPE, "", TEST_USER_ID))
            print(f"    >> Raw company-tier vector results: {len(raw)}")
            if raw:
                for ri, (rdoc, rscore) in enumerate(raw[:3]):
                    rtext = " ".join(str(getattr(rdoc, "page_content", "") or "").split()).strip()
                    print(f"       Raw[{ri}] score={rscore} text={rtext[:150]}...")
            continue

        for ci, doc in enumerate(docs[:5]):
            metadata = getattr(doc, "metadata", {}) or {}
            text = " ".join(str(getattr(doc, "page_content", "") or "").split()).strip()
            print(f"\n    Chunk {ci+1}:")
            print(f"      doc_id: {metadata.get('document_id', 'N/A')}")
            print(f"      source: {metadata.get('source_name', metadata.get('source', 'N/A'))}")
            print(f"      page:   {metadata.get('page', 'N/A')}")
            print(f"      text:   {text[:300]}...")
    except Exception as exc:
        print(f"    >> RETRIEVAL ERROR: {exc}")
        import traceback
        traceback.print_exc()
        continue

    # Stage 3: Context Compression
    print(f"\n[3] CONTEXT COMPRESSION:")
    try:
        compressed = compress_context_for_question(question, docs)
        context = compressed.get("context", "")
        print(f"    Context length: {len(context)} chars")
        print(f"    Estimated tokens: {compressed.get('estimated_tokens', 'N/A')}")
        if not context.strip():
            print(f"    >> FAILURE: Context compression produced empty context!")
            continue
        print(f"    Preview: {compressed.get('preview', 'N/A')[:300]}...")
    except Exception as exc:
        print(f"    >> CONTEXT ERROR: {exc}")
        continue

    # Stage 4: Prompt Assembly
    print(f"\n[4] PROMPT ASSEMBLY:")
    prompt = format_answer_prompt(context, question)
    print(f"    Prompt length: {len(prompt)} chars")

    # Stage 5: LLM Generation
    print(f"\n[5] LLM GENERATION:")
    try:
        from backend.rag.rag_prompts import get_llm
        llm = get_llm()
        started = time.perf_counter()
        response = llm.invoke(prompt)
        elapsed = round(time.perf_counter() - started, 3)
        answer = str(getattr(response, "text", getattr(response, "content", "")) or "").strip()
        print(f"    Generation time: {elapsed}s")
        print(f"    Answer length: {len(answer)} chars, {len(answer.split())} words")
        print(f"    Answer: {answer[:500]}")

        if not answer:
            print(f"    >> FAILURE: LLM returned empty answer!")
        elif "not found" in answer.lower():
            print(f"    >> WARNING: LLM says 'not found' despite having context!")
        elif len(answer.split()) < 10:
            print(f"    >> WARNING: Answer is very short ({len(answer.split())} words)")
        else:
            print(f"    >> OK: Answer looks reasonable")
    except Exception as exc:
        print(f"    >> LLM ERROR: {exc}")

print(f"\n{'='*100}")
print("DIAGNOSIS COMPLETE")
print("=" * 100)
