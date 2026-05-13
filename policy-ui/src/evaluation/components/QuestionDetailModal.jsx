import { X, ChevronRight } from "lucide-react";
import { useEffect, useRef } from "react";

function MetricRow({ label, value, highlight }) {
  if (value == null) return null;
  const pct = typeof value === "number" ? `${(value * 100).toFixed(1)}%` : String(value);
  const cls =
    typeof value === "number"
      ? value >= 0.75
        ? "metric-good"
        : value >= 0.5
        ? "metric-medium"
        : "metric-bad"
      : "";
  return (
    <div className={`eval-modal-metric${highlight ? " highlight" : ""}`}>
      <span className="eval-modal-metric-label">{label}</span>
      <span className={`eval-modal-metric-value ${cls}`}>{pct}</span>
    </div>
  );
}

function Section({ title, children }) {
  return (
    <div className="eval-modal-section">
      <h4 className="eval-modal-section-title">{title}</h4>
      {children}
    </div>
  );
}

export default function QuestionDetailModal({ result, onClose }) {
  const overlayRef = useRef(null);

  useEffect(() => {
    const handler = (e) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [onClose]);

  if (!result) return null;

  const { question, generated_answer, ground_truth, retrieval, generation, overall, scores, latency_ms, error } = result;

  return (
    <div
      className="eval-modal-overlay"
      ref={overlayRef}
      onClick={(e) => e.target === overlayRef.current && onClose()}
      id="eval-modal-overlay"
    >
      <div className="eval-modal" role="dialog" aria-modal="true" aria-label="Question Detail">
        {/* Header */}
        <div className="eval-modal-header">
          <h3 className="eval-modal-title">
            <ChevronRight size={18} className="eval-modal-title-icon" />
            Question Detail
          </h3>
          <button className="eval-modal-close" onClick={onClose} id="eval-modal-close" aria-label="Close modal">
            <X size={20} />
          </button>
        </div>

        <div className="eval-modal-body">
          {/* Question */}
          <Section title="Question">
            <p className="eval-modal-text eval-modal-question">{question}</p>
          </Section>

          {error && (
            <Section title="Error">
              <p className="eval-modal-error">{error}</p>
            </Section>
          )}

          {/* Answer + Ground truth */}
          <div className="eval-modal-answers">
            <Section title="Generated Answer">
              <p className="eval-modal-text">{generated_answer || <em>—</em>}</p>
            </Section>
            <Section title="Ground Truth">
              <p className="eval-modal-text eval-modal-truth">{ground_truth || <em>—</em>}</p>
            </Section>
          </div>

          {/* Top-level scores */}
          <Section title="Scores">
            <div className="eval-modal-metrics-grid">
              <MetricRow label="Retrieval Score" value={scores?.retrieval_score} highlight />
              <MetricRow label="Generation Score" value={scores?.generation_score} highlight />
              <MetricRow label="Semantic Accuracy" value={scores?.semantic_accuracy_score} highlight />
              <MetricRow label="RAG Score" value={scores?.rag_score} highlight />
            </div>
          </Section>

          {/* Retrieval metrics */}
          {retrieval && Object.keys(retrieval).length > 0 && (
            <Section title="Retrieval Metrics">
              <div className="eval-modal-metrics-grid">
                <MetricRow label="Precision@K" value={retrieval.precision_at_k} />
                <MetricRow label="Recall@K" value={retrieval.recall_at_k} />
                <MetricRow label="F1 Score" value={retrieval.f1_score} />
                <MetricRow label="MRR" value={retrieval.mrr} />
                <MetricRow label="MAP" value={retrieval.map} />
                <MetricRow label="Context Relevance" value={retrieval.context_relevance_score} />
                <MetricRow label="Context Recall" value={retrieval.context_recall} />
                <MetricRow label="Context Precision" value={retrieval.context_precision} />
                <MetricRow label="Context Sufficiency" value={retrieval.context_sufficiency} />
              </div>
            </Section>
          )}

          {/* Generation metrics */}
          {generation && Object.keys(generation).length > 0 && (
            <Section title="Generation Metrics">
              <div className="eval-modal-metrics-grid">
                <MetricRow label="Answer Relevance" value={generation.answer_relevance} />
                <MetricRow label="Faithfulness" value={generation.faithfulness} />
                <MetricRow label="Hallucination Score" value={generation.hallucination_score} />
                <MetricRow label="BLEU" value={generation.bleu} />
                <MetricRow label="ROUGE-L" value={generation.rouge_l} />
                <MetricRow label="METEOR" value={generation.meteor} />
                <MetricRow label="BERTScore F1" value={generation.bertscore_f1} />
                <MetricRow label="Answer Coverage" value={generation.answer_coverage} />
              </div>
            </Section>
          )}

          {/* Overall metrics */}
          {overall && Object.keys(overall).length > 0 && (
            <Section title="Overall Metrics">
              <div className="eval-modal-metrics-grid">
                <MetricRow label="Exact Match" value={overall.exact_match} />
                <MetricRow label="Semantic Similarity" value={overall.semantic_similarity} />
                <MetricRow label="Answer Correctness" value={overall.answer_correctness} />
                <MetricRow label="Answer Coverage" value={overall.answer_coverage} />
                <MetricRow label="Noise Sensitivity" value={overall.noise_sensitivity} />
              </div>
              {overall.latency && (
                <div className="eval-modal-latency">
                  <span>Retrieval: <strong>{overall.latency.retrieval_time != null ? `${overall.latency.retrieval_time}s` : "—"}</strong></span>
                  <span>Generation: <strong>{overall.latency.generation_time != null ? `${overall.latency.generation_time}s` : "—"}</strong></span>
                  <span>Total: <strong>{overall.latency.total_time != null ? `${overall.latency.total_time}s` : "—"}</strong></span>
                  {latency_ms && <span>Round-trip: <strong>{latency_ms}ms</strong></span>}
                </div>
              )}
            </Section>
          )}
        </div>
      </div>
    </div>
  );
}
