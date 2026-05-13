# Enterprise RAG Pipeline: Full Audit & Semantic Retrieval Overhaul

Complete audit of the retrieval → reranking → grounding → evaluation pipeline, with surgical fixes to eliminate semantic contamination, keyword over-boosting, and pipeline instability.

---

## User Review Required

> [!IMPORTANT]
> This plan makes **significant ranking formula changes** that will shift retrieval behavior for all queries. The test questions you provided will be validated, but overall behavior may change for edge cases.

> [!WARNING]
> The hybrid fusion weights, candidate scoring, and vector similarity gate logic are all being tightened. If your corpus has poorly embedded chunks, some previously-returned results may be dropped.

---

## Open Questions

> [!IMPORTANT]
> 1. **Cross-encoder model availability**: Is the `cross-encoder/ms-marco-MiniLM-L-6-v2` model currently loaded successfully, or is it falling back to vector-similarity? (This affects how much the reranking changes matter.)
> 2. **Test validation**: After changes, should I run the 8 Q&A pairs you provided as automated regression tests, or do you want to validate manually?

---

## Audit Findings

### Root Cause Analysis — 16 Failure Points Identified

| # | Stage | Failure | Severity | File |
|---|-------|---------|----------|------|
| 1 | **Candidate scoring** | `_weighted_rank_score`: When `raw_score=None`, score = `0.65*keyword + 0.35*title_boost` — **100% lexical, zero semantic signal** | 🔴 CRITICAL | [ranking_entries.py](file:///c:/Users/vikil/OneDrive/Pictures/Desktop/policy_app/backend/rag/ranking_entries.py#L98-L105) |
| 2 | **Candidate scoring** | `hybrid_score` formula: 18+ additive boost components (domain_boost, entitlement_boost, leave_phrase_boost, policy_signal_boost, etc.) stack up to ~0.55 points of lexical boosts on top of only 0.56 semantic weight | 🔴 CRITICAL | [ranking_entries.py](file:///c:/Users/vikil/OneDrive/Pictures/Desktop/policy_app/backend/rag/ranking_entries.py#L660-L681) |
| 3 | **Vector gate** | `_passes_vector_similarity_gate`: Chunks with `raw_score=None` can pass with just `lexical_signal >= 0.18` — keyword-only rescue path | 🔴 CRITICAL | [ranking_entries.py](file:///c:/Users/vikil/OneDrive/Pictures/Desktop/policy_app/backend/rag/ranking_entries.py#L134-L165) |
| 4 | **Hybrid fusion** | `keyword_score` metadata set to `max(existing, bm25*0.35)` — BM25 silently inflates keyword_score used downstream | 🟡 HIGH | [hybrid_retrieval.py](file:///c:/Users/vikil/OneDrive/Pictures/Desktop/policy_app/backend/rag/hybrid_retrieval.py#L272-L278) |
| 5 | **BM25 scoring** | BM25 adds `exact_hits*0.22 + phrase_hits*0.28 + policy_hits*0.01 + completeness*0.2` — arbitrary additive boosts inflate BM25 raw scores | 🟡 HIGH | [hybrid_retrieval.py](file:///c:/Users/vikil/OneDrive/Pictures/Desktop/policy_app/backend/rag/hybrid_retrieval.py#L251-L256) |
| 6 | **Candidate scoring** | `combined_relevance = max(weighted_score, hybrid_score, hybrid_seed_score)` — max() means whichever signal is highest wins, so a high keyword-driven hybrid_score can override a low semantic signal | 🔴 CRITICAL | [ranking_entries.py](file:///c:/Users/vikil/OneDrive/Pictures/Desktop/policy_app/backend/rag/ranking_entries.py#L701) |
| 7 | **Candidate scoring** | Additive direct_keyword_boost of 0.06 for ANY keyword match (even generic ones like "policy") | 🟡 HIGH | [ranking_entries.py](file:///c:/Users/vikil/OneDrive/Pictures/Desktop/policy_app/backend/rag/ranking_entries.py#L597) |
| 8 | **Reranking** | `title_boost` weight in `_metadata_boost_score` is 0.45 — title dominates metadata boost | 🟡 HIGH | [reranking.py](file:///c:/Users/vikil/OneDrive/Pictures/Desktop/policy_app/backend/rag/reranking.py#L436-L444) |
| 9 | **Domain filter** | `domain_filter` is too broad: "security" domain accepts any page with "security" in text, matching HR security sections, personnel security, etc. | 🟡 HIGH | [ranking_entries.py](file:///c:/Users/vikil/OneDrive/Pictures/Desktop/policy_app/backend/rag/ranking_entries.py#L391-L423) |
| 10 | **No semantic cluster filter** | After reranking, no semantic cluster pruning — unrelated policy chunks from different domains enter final context | 🔴 CRITICAL | [ranking_entries.py](file:///c:/Users/vikil/OneDrive/Pictures/Desktop/policy_app/backend/rag/ranking_entries.py#L1291-L1295) |
| 11 | **Evaluator** | `_evaluate_generation` compares answer against ALL retrieved_chunks, not just supporting cluster — dilutes faithfulness/grounding scores | 🟡 HIGH | [rag_evaluator.py](file:///c:/Users/vikil/OneDrive/Pictures/Desktop/policy_app/backend/services/rag_evaluator.py#L475-L496) |
| 12 | **Reranking fallback** | When cross-encoder unavailable, `cross_encoder_score = semantic_vector` — this is OK but then `rerank_score = max(cross_encoder_score, fallback_base_score)` and fallback_base_score itself has 0.12*bm25 + 0.08*keyword | 🟡 MEDIUM | [reranking.py](file:///c:/Users/vikil/OneDrive/Pictures/Desktop/policy_app/backend/rag/reranking.py#L572-L578) |
| 13 | **Latency** | No request-scoped caching for embedding computations during `build_candidate_entry` — `question_chunk_similarity` called for every chunk | 🟡 MEDIUM | [ranking_entries.py](file:///c:/Users/vikil/OneDrive/Pictures/Desktop/policy_app/backend/rag/ranking_entries.py#L557-L559) |
| 14 | **Voice WS** | `_invoke_handle_ask_request` has signature introspection fallback that passes `SessionLocal` positionally — fragile | 🟡 MEDIUM | [voice_ws.py](file:///c:/Users/vikil/OneDrive/Pictures/Desktop/policy_app/backend/routes/voice_ws.py#L131-L152) |
| 15 | **Streaming** | SSE streaming is clean (1-token chunks) — no buffering issue found. `STREAM_TARGET_CHUNK_SIZE=1` already set. | ✅ OK | [config.py](file:///c:/Users/vikil/OneDrive/Pictures/Desktop/policy_app/backend/rag/config.py#L542) |
| 16 | **Keyword multiplier** | `_keyword_intent_multiplier` returns up to 1.3x for policy queries — amplifies keyword contamination | 🟡 MEDIUM | [ranking_entries.py](file:///c:/Users/vikil/OneDrive/Pictures/Desktop/policy_app/backend/rag/ranking_entries.py#L331-L348) |

---

## Proposed Changes

### Component 1: Candidate Scoring Overhaul

#### [MODIFY] [ranking_entries.py](file:///c:/Users/vikil/OneDrive/Pictures/Desktop/policy_app/backend/rag/ranking_entries.py)

**Fix #1 — `_weighted_rank_score` null raw_score path (Line 98-105)**
- When `raw_score is None`, current: `0.65*keyword + 0.35*title_boost` (100% lexical)
- **Change to**: `0.30*keyword + 0.10*title_boost` with max cap of 0.40
- This ensures keyword-only chunks cannot score higher than 0.40 without vector support

**Fix #2 — Remove/reduce additive boost stacking in `build_candidate_entry` (Lines 597-680)**
- **Remove**: `direct_keyword_boost` (line 597) — generic keyword match adding 0.06 unconditionally
- **Reduce**: `domain_boost` from `0.03*len(domains)` → `0.01*len(domains)`, cap at 0.03
- **Reduce**: `leave_phrase_boost` from 0.10 → 0.04
- **Reduce**: `entitlement_boost` from 0.08+0.04 → 0.03+0.02
- **Reduce**: `policy_signal_boost` from 0.03 → 0.01
- **Reduce**: `numeric_signal_boost` from 0.08 → 0.04
- **Remove**: Hardcoded "password" and "leave" similarity additive boosts (lines 648-651)

**Fix #3 — Revise `hybrid_score` formula (Lines 660-681)**
- **Change semantic weight**: 0.56 → 0.70
- **Reduce keyword weight**: 0.08 → 0.04
- **Reduce lexical_similarity weight**: 0.04 → 0.02
- **Reduce BM25 weight**: 0.05 → 0.02
- **Reduce title_boost weight**: 0.02 → 0.01
- **Reduce RRF weight**: 0.03 → 0.01
- **Cap total additive boosts** to max 0.15 (currently can reach ~0.55)

**Fix #4 — Revise `combined_relevance` (Line 701)**
- Current: `max(weighted_score, hybrid_score, hybrid_seed_score)` — max lets keyword-heavy signal dominate
- **Change to**: weighted average: `0.50*weighted_score + 0.35*hybrid_score + 0.15*hybrid_seed_score`
- This prevents a single high-boost signal from overriding semantic ranking

**Fix #5 — Reduce `_keyword_intent_multiplier` (Lines 331-348)**
- Reduce from 1.3/1.2/1.1 → 1.10/1.05/1.02
- Keyword intent should be a weak signal, not a 30% amplifier

---

### Component 2: Vector Similarity Gate Hardening

#### [MODIFY] [ranking_entries.py](file:///c:/Users/vikil/OneDrive/Pictures/Desktop/policy_app/backend/rag/ranking_entries.py)

**Fix #6 — `_passes_vector_similarity_gate` (Lines 134-165)**
- **Remove** the `raw_score is None` automatic pass-through (lines 152-157)
- **Require** either `semantic_signal >= MIN_VECTOR_SIMILARITY` (0.40) OR `cross_encoder_score >= 0.45`
- Keyword-only chunks with no vector support must NOT survive the gate
- Keep strict lexical support as a rescue ONLY when `relevance_density >= RELEVANCE_DENSITY_MIN` AND `final_score >= 0.45`

---

### Component 3: Semantic Cluster Filtering (Post-Reranking)

#### [MODIFY] [ranking_entries.py](file:///c:/Users/vikil/OneDrive/Pictures/Desktop/policy_app/backend/rag/ranking_entries.py)

**Fix #7 — Add semantic cluster pruning after reranking (around line 1291)**
- After `reranked_entries` is produced, call `select_semantic_cluster()` from `chunk_quality.py` 
- Use the top-ranked chunk as anchor
- Only keep chunks with `semantic_chunk_similarity >= 0.62` to anchor OR `same_page_or_section`
- Reject chunks from different policy domains (HR leave vs IT security vs personnel governance)
- This is the **most impactful change** — directly prevents the "workstation policy" → "HR leave" contamination

---

### Component 4: Hybrid Fusion Weight Rebalancing

#### [MODIFY] [hybrid_retrieval.py](file:///c:/Users/vikil/OneDrive/Pictures/Desktop/policy_app/backend/rag/hybrid_retrieval.py)

**Fix #8 — Reduce BM25 inflation of keyword_score (Lines 272-278)**
- Change `max(existing, bm25*0.35)` → `max(existing, bm25*0.15)`
- BM25 should not silently inflate keyword_score used in downstream ranking

**Fix #9 — Reduce BM25 additive scoring boosts (Lines 251-256)**
- Reduce `exact_hits*0.22` → `exact_hits*0.10`
- Reduce `phrase_hits*0.28` → `phrase_hits*0.12`
- Remove `policy_hits*0.01` (generic policy term counting should not boost BM25)
- Reduce `completeness*0.2` → `completeness*0.08`

---

### Component 5: Reranking Refinement

#### [MODIFY] [reranking.py](file:///c:/Users/vikil/OneDrive/Pictures/Desktop/policy_app/backend/rag/reranking.py)

**Fix #10 — Reduce `_metadata_boost_score` title_boost weight (Lines 436-444)**
- Change title_boost weight from 0.45 → 0.15
- Increase domain_keyword_boost weight from 0.20 → 0.30
- Increase context_completeness weight from 0.20 → 0.25
- Increase section_intent_boost weight from 0.15 → 0.30

**Fix #11 — Reduce `_fallback_rank_score` BM25/keyword influence (Lines 331-354)**
- Change BM25 weight from 0.12 → 0.06
- Change keyword weight from 0.08 → 0.04
- Increase vector weight from 0.72 → 0.82
- Reduce exact_signal from 0.08 → 0.08 (keep)

**Fix #12 — Reduce `entry_keyword_boost` max caps (Lines 195-225)**
- Reduce max keyword boost from 0.18 → 0.10
- Reduce base_boost tiers: 0.03/0.05/0.07/0.08 → 0.02/0.03/0.04/0.05
- Reduce boosted_bonus from min(0.06) → min(0.03)
- Reduce keyword_intent_multiplier impact from 1.35 → 1.10

---

### Component 6: Evaluator Fix — Supporting Chunk Cluster

#### [MODIFY] [rag_evaluator.py](file:///c:/Users/vikil/OneDrive/Pictures/Desktop/policy_app/backend/services/rag_evaluator.py)

**Fix #13 — `_evaluate_generation` should use supporting_chunks (Lines 475-496)**
- Already partially fixed: line 287 passes `supporting_chunks or retrieved_chunks`
- Fix `answer_support_scores` (line 487-491): use `supporting_chunks` instead of `retrieved_chunks`
- Fix `exact_grounding_ratio` (line 493-497): use `supporting_chunks` instead of `retrieved_chunks`
- This prevents faithfulness being diluted by unrelated chunks in the retrieved set

---

### Component 7: Voice WebSocket Fix

#### [MODIFY] [voice_ws.py](file:///c:/Users/vikil/OneDrive/Pictures/Desktop/policy_app/backend/routes/voice_ws.py)

**Fix #14 — `_invoke_handle_ask_request` signature handling (Lines 131-152)**
- Remove the complex `inspect.signature` introspection
- Always call `handle_ask_request(query, request, current_user, db_factory=SessionLocal)` with keyword arg
- Remove the positional fallback that was causing crashes

---

### Component 8: Context Density Filtering

#### [MODIFY] [ranking_entries.py](file:///c:/Users/vikil/OneDrive/Pictures/Desktop/policy_app/backend/rag/ranking_entries.py)

**Fix #15 — Add strict density check in `filter_relevant_entries` (around line 836)**
- After `_passes_vector_similarity_gate`, add: reject chunks where `relevance_density < RELEVANCE_DENSITY_MIN` AND `semantic_signal < 0.45`
- This filters out broad policy sections, generic governance pages, and TOC-like pages that pass the vector gate but have low density

---

### Component 9: Config Tuning

#### [MODIFY] [config.py](file:///c:/Users/vikil/OneDrive/Pictures/Desktop/policy_app/backend/rag/config.py)

**Fix #16 — Adjust thresholds**
- `HYBRID_BM25_WEIGHT`: 0.14 → 0.06 (reduce BM25 contribution in fusion)
- `HYBRID_POLICY_BOOST_WEIGHT`: 0.01 → 0.005 (reduce generic policy boost)
- `MIN_VECTOR_SIMILARITY`: 0.40 → 0.42 (slightly tighter vector gate)
- `MIN_RELEVANT_ANSWER_SCORE`: 0.45 → 0.48 (slightly tighter answer threshold)

---

## Verification Plan

### Automated Tests

1. **Run the 8 Q&A test pairs** provided by the user against the modified pipeline:
   - Q1: Casual/sick leave entitlement → expect "12 days" 
   - Q2: Privilege leave → expect "22 days"
   - Q3: Unused casual/sick leave → expect "lapses at end of year"
   - Q4: Max privilege leave carry forward → expect "90 days"
   - Q5: What must employees do before taking leave → expect "prior approval through leave application system"
   - Q6: Leave balances exhausted → expect "leave without pay with prior consent from HR"
   - Q7: Leave type when unwell → expect "sick leave"
   - Q8: Leave for unplanned personal → expect "casual leave"

2. **Run contamination test**: Ask "What is workstation policy purpose?" and verify:
   - ✅ Returns workstation security policy chunk
   - ❌ Does NOT return HR leave, personnel security, or employee governance chunks

3. **Run cross-domain isolation test**: Ask security-domain question, verify no leave-domain chunks appear

### Manual Verification
- Start backend, run 2-3 queries through the UI
- Check `rag.log` for `POST_RETRIEVAL_RERANKING` events showing correct score distributions
- Verify voice WebSocket connects without crashes
- Verify SSE streaming delivers tokens without buffering delays
