# Production RAG Pipeline

## Architecture

1. Query normalization
   - Normalize telegraphic questions.
   - Build a retrieval profile with focus terms, policy-domain hints, numeric intent, and expansion terms.

2. Hybrid retrieval
   - Run filtered vector retrieval first.
   - In parallel, run scoped BM25 retrieval over the cached document snapshot.
   - If vector retrieval is weak, retry with an expanded query and larger `top_k`.
   - Fuse vector and BM25 candidates into a shared hybrid score.

3. Deduplication and diversity
   - Collapse duplicates by `(document_id, page)` plus semantic similarity.
   - Preserve distinct evidence while suppressing repeated chunks and repeated documents.
   - Apply MMR-style selection to keep diverse evidence across sources and pages.

4. Reranking
   - Cross-encoder rerank when the model is available.
   - Fall back to heuristic reranking when it is not.
   - Boost exact query matches, policy keywords, and context completeness.
   - Penalize repeated chunks from the same document.

5. Context assembly
   - Keep only the top 3-5 high-quality chunks.
   - Merge overlapping chunks from the same source/page.
   - Remove near-duplicate sentences.
   - Preserve complete, grounded sentences inside the token budget.

6. Grounded generation
   - Send only merged, filtered context to the model.
   - Require the model to answer from context only.
   - If the answer exists in context, the model must answer and must not say "Not found in document".
   - If the model still fails, recover using numeric consensus, extractive fallback, or chunk-grounded fallback.

7. Logging and evaluation
   - Log retrieval retries, hybrid fusion scores, dedup counts, rerank score deltas, and final selected chunks.
   - Measure retrieval score, answer relevance, answer coverage, semantic accuracy, and hallucination risk.

## Stage Pseudocode

```text
normalize_query(question):
  rewritten = query_normalizer(question)
  profile = build_query_profile(rewritten)
  return profile
```

```text
retrieve_candidates(question, scope):
  start vector search with strict scope filters
  start BM25 search over scoped snapshot in parallel
  if vector results are weak:
    retry vector search with expanded query and larger top_k
  fuse(vector_results, bm25_results)
  return fused_candidates
```

```text
rank_candidates(question, candidates):
  build scoring entries
  drop weak vector-only candidates unless lexical/exact-match evidence rescues them
  rerank with cross-encoder when available
  apply keyword, policy, completeness, and repeat-document adjustments
  run MMR selection for diverse final candidates
  return top candidates
```

```text
build_context(question, ranked_candidates):
  group overlapping chunks by document/page
  merge unique sentences
  remove near-duplicate sentences globally
  keep complete sentences only
  stop at token budget and 3-5 sections
  return compressed_context
```

```text
answer(question, context):
  prompt model with strict grounding rules
  if model answer is unsupported:
    recover from numeric consensus or extractive fallback
  if context is relevant, never return "not found" unless recovery also fails
  return answer + top source
```

## Key Algorithms

- BM25
  - Scoped lexical retrieval over the snapshot cache.
  - Used for exact terms, phrase-heavy questions, and vector misses.

- Hybrid score fusion
  - Weighted combination of normalized vector score, normalized BM25 score, reciprocal rank fusion, exact-match boosts, policy-keyword boosts, and context completeness.

- Semantic deduplication
  - Duplicates are removed using shared page identity and semantic similarity, not chunk IDs alone.

- MMR
  - Selects a small context set that balances relevance with diversity across documents/pages.

- Cross-encoder reranking
  - Reorders the best candidates using semantic pair scoring when the local model is present.

## Example Flow

Question: `How many casual leave days are allowed?`

1. Query profile extracts `casual`, `leave`, `days`, `allowed`, numeric intent.
2. Vector search finds several leave-policy chunks, plus a generic approval chunk.
3. BM25 strongly matches the entitlement chunk because it contains `casual leave`, `12 days`, and `entitlement`.
4. Hybrid fusion boosts the entitlement chunk above generic leave procedure chunks.
5. Reranking penalizes repeated chunks from the same document section.
6. Context builder merges overlapping entitlement chunks and removes repeated sentences.
7. The model receives only the best grounded sections and answers with the supported entitlement instead of "Not found in document".
