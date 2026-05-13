import API from "./api";

// ─── In-memory result cache ────────────────────────────────────────────────
const _resultCache = new Map();

function normalizeEvaluationItem(itemOrQuestion, maybeGroundTruth) {
  if (typeof itemOrQuestion === "string") {
    return {
      question: itemOrQuestion,
      ground_truth: maybeGroundTruth || "",
    };
  }

  const item = itemOrQuestion && typeof itemOrQuestion === "object" ? itemOrQuestion : {};
  return {
    question: String(item.question || "").trim(),
    ground_truth: String(
      item.ground_truth ??
        item.groundTruth ??
        item.expected_answer ??
        item.expectedAnswer ??
        ""
    ).trim(),
    supporting_chunks: Array.isArray(item.supporting_chunks)
      ? item.supporting_chunks
      : Array.isArray(item.supportingChunks)
      ? item.supportingChunks
      : Array.isArray(item.retrieved_chunks)
      ? item.retrieved_chunks
      : Array.isArray(item.retrievedChunks)
      ? item.retrievedChunks
      : [],
    generated_answer: String(item.generated_answer ?? item.generatedAnswer ?? "").trim(),
    scope: String(item.scope || "all").trim(),
    document_id: String(item.document_id ?? item.documentId ?? "").trim(),
    mode: String(item.mode || "").trim(),
    relevant_chunks: Array.isArray(item.relevant_chunks)
      ? item.relevant_chunks
      : Array.isArray(item.relevantChunks)
      ? item.relevantChunks
      : [],
    retrieval_time: item.retrieval_time ?? item.retrievalTime ?? null,
    generation_time: item.generation_time ?? item.generationTime ?? null,
    top_k: item.top_k ?? item.topK ?? null,
    metadata: item.metadata && typeof item.metadata === "object" ? item.metadata : {},
  };
}

function _cacheKey(itemOrQuestion, maybeGroundTruth) {
  const item = normalizeEvaluationItem(itemOrQuestion, maybeGroundTruth);
  return JSON.stringify({
    question: item.question,
    ground_truth: item.ground_truth,
    scope: item.scope,
    document_id: item.document_id,
    mode: item.mode,
    supporting_chunks: item.supporting_chunks,
    generated_answer: item.generated_answer,
    relevant_chunks: item.relevant_chunks,
  });
}

export function getCachedResult(itemOrQuestion, maybeGroundTruth) {
  return _resultCache.get(_cacheKey(itemOrQuestion, maybeGroundTruth)) ?? null;
}

export function setCachedResult(itemOrQuestion, maybeGroundTruth, result) {
  _resultCache.set(_cacheKey(itemOrQuestion, maybeGroundTruth), result);
}

export function clearEvaluationCache() {
  _resultCache.clear();
}

// ─── Single question evaluation ────────────────────────────────────────────
export async function evaluateSingle(itemOrQuestion, maybeGroundTruth) {
  const evaluationItem = normalizeEvaluationItem(itemOrQuestion, maybeGroundTruth);
  const cached = getCachedResult(evaluationItem);
  if (cached) return { ...cached, _fromCache: true };

  const startTime = performance.now();
  const response = await API.post("/evaluate", {
    question: evaluationItem.question,
    ground_truth: evaluationItem.ground_truth,
    supporting_chunks: evaluationItem.supporting_chunks,
    generated_answer: evaluationItem.generated_answer,
    scope: evaluationItem.scope,
    document_id: evaluationItem.document_id,
    mode: evaluationItem.mode,
    relevant_chunks: evaluationItem.relevant_chunks,
    retrieval_time: evaluationItem.retrieval_time,
    generation_time: evaluationItem.generation_time,
    top_k: evaluationItem.top_k,
    metadata: evaluationItem.metadata,
  });
  const latency = Math.round(performance.now() - startTime);

  const result = {
    ...evaluationItem,
    latency_ms: latency,
    ...response.data,
  };

  setCachedResult(evaluationItem, null, result);
  return result;
}

// ─── Batch evaluation with concurrency limit ───────────────────────────────
export async function evaluateBatch(questions, { concurrency = 4, onProgress } = {}) {
  const results = new Array(questions.length).fill(null);
  let completed = 0;
  let index = 0;

  async function runNext() {
    while (index < questions.length) {
      const current = index++;
      const evaluationItem = normalizeEvaluationItem(questions[current]);
      try {
        results[current] = await evaluateSingle(evaluationItem);
      } catch (err) {
        results[current] = {
          ...evaluationItem,
          error: err?.message || "Evaluation failed",
          latency_ms: null,
          generated_answer: null,
          scores: { retrieval_score: 0, generation_score: 0, rag_score: 0, semantic_accuracy_score: 0 },
          retrieval: {},
          generation: {},
          overall: { semantic_similarity: 0, answer_coverage: 0 },
        };
      }
      completed++;
      onProgress?.(completed, questions.length, results[current]);
    }
  }

  const workers = Array.from({ length: Math.min(concurrency, questions.length) }, runNext);
  await Promise.all(workers);
  return results;
}

// ─── Export helpers ────────────────────────────────────────────────────────
export function resultsToCSV(results) {
  const headers = [
    "Question",
    "Generated Answer",
    "Ground Truth",
    "Retrieval Score",
    "Generation Score",
    "Semantic Similarity",
    "RAG Score",
    "Latency (ms)",
    "Error",
  ];

  const escape = (val) => {
    if (val == null) return "";
    const str = String(val).replace(/"/g, '""');
    return `"${str}"`;
  };

  const rows = results.map((r) => [
    escape(r.question),
    escape(r.generated_answer),
    escape(r.ground_truth),
    escape(r.scores?.retrieval_score ?? ""),
    escape(r.scores?.generation_score ?? ""),
    escape(r.overall?.semantic_similarity ?? ""),
    escape(r.scores?.rag_score ?? ""),
    escape(r.latency_ms ?? ""),
    escape(r.error ?? ""),
  ]);

  return [headers.map(escape).join(","), ...rows.map((r) => r.join(","))].join("\n");
}

export function downloadFile(content, filename, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}
