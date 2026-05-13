import { useMemo } from "react";
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  RadarChart,
  PolarGrid,
  PolarAngleAxis,
  PolarRadiusAxis,
  Radar,
  ScatterChart,
  Scatter,
  Cell,
} from "recharts";

const COLORS = {
  retrieval: "#6366f1",
  generation: "#22d3ee",
  rag: "#a78bfa",
  semantic: "#34d399",
  bad: "#f87171",
  medium: "#fbbf24",
  good: "#34d399",
};

function StatCard({ label, value, color, sub }) {
  return (
    <div className="eval-stat-card" style={{ borderColor: color }}>
      <p className="eval-stat-label">{label}</p>
      <p className="eval-stat-value" style={{ color }}>
        {value != null ? `${(value * 100).toFixed(1)}%` : "—"}
      </p>
      {sub && <p className="eval-stat-sub">{sub}</p>}
    </div>
  );
}

function safeMean(arr) {
  const valid = arr.filter((v) => v != null && !isNaN(v));
  if (!valid.length) return null;
  return valid.reduce((a, b) => a + b, 0) / valid.length;
}

const CustomTooltip = ({ active, payload, label }) => {
  if (!active || !payload?.length) return null;
  return (
    <div className="eval-chart-tooltip">
      <p className="eval-tooltip-label">{label}</p>
      {payload.map((p) => (
        <p key={p.dataKey} style={{ color: p.color }}>
          {p.name}: {(p.value * 100).toFixed(1)}%
        </p>
      ))}
    </div>
  );
};

export default function MetricsCharts({ results }) {
  const {
    avgRetrieval,
    avgGeneration,
    avgRAG,
    avgSemantic,
    perQuestion,
    radarData,
    distributionData,
    bestQ,
    worstQ,
  } = useMemo(() => {
    if (!results?.length) return {};

    const scores = results.map((r) => ({
      retrieval: r.scores?.retrieval_score ?? null,
      generation: r.scores?.generation_score ?? null,
      rag: r.scores?.rag_score ?? null,
      semantic: r.overall?.semantic_similarity ?? null,
    }));

    const avgRetrieval = safeMean(scores.map((s) => s.retrieval));
    const avgGeneration = safeMean(scores.map((s) => s.generation));
    const avgRAG = safeMean(scores.map((s) => s.rag));
    const avgSemantic = safeMean(scores.map((s) => s.semantic));

    // Per-question bar chart (max 30 labels to avoid crowding)
    const step = Math.max(1, Math.ceil(results.length / 30));
    const perQuestion = results
      .filter((_, i) => i % step === 0)
      .map((r, i) => ({
        name: `Q${i * step + 1}`,
        Retrieval: r.scores?.retrieval_score ?? 0,
        Generation: r.scores?.generation_score ?? 0,
        "RAG Score": r.scores?.rag_score ?? 0,
      }));

    // Radar data
    const radarData = [
      { metric: "Retrieval", value: avgRetrieval ?? 0 },
      { metric: "Generation", value: avgGeneration ?? 0 },
      { metric: "RAG Score", value: avgRAG ?? 0 },
      { metric: "Semantic Sim.", value: avgSemantic ?? 0 },
      {
        metric: "Faithfulness",
        value: safeMean(results.map((r) => r.generation?.faithfulness ?? null)) ?? 0,
      },
      {
        metric: "Answer Coverage",
        value: safeMean(results.map((r) => r.overall?.answer_coverage ?? null)) ?? 0,
      },
    ];

    // Histogram – RAG score distribution (10 buckets)
    const buckets = Array.from({ length: 10 }, (_, i) => ({
      range: `${i * 10}–${(i + 1) * 10}%`,
      count: 0,
    }));
    results.forEach((r) => {
      const s = r.scores?.rag_score ?? 0;
      const idx = Math.min(9, Math.floor(s * 10));
      buckets[idx].count++;
    });
    const distributionData = buckets;

    // Best / worst
    const sorted = [...results].sort(
      (a, b) => (b.scores?.rag_score ?? 0) - (a.scores?.rag_score ?? 0)
    );
    const bestQ = sorted[0];
    const worstQ = sorted[sorted.length - 1];

    return {
      avgRetrieval,
      avgGeneration,
      avgRAG,
      avgSemantic,
      perQuestion,
      radarData,
      distributionData,
      bestQ,
      worstQ,
    };
  }, [results]);

  if (!results?.length)
    return <p className="eval-charts-empty">Run evaluation to see charts.</p>;

  return (
    <div className="eval-charts-wrapper">
      {/* KPI Cards */}
      <div className="eval-stat-cards">
        <StatCard label="Avg Retrieval Score" value={avgRetrieval} color={COLORS.retrieval} sub="Precision, recall & context quality" />
        <StatCard label="Avg Generation Score" value={avgGeneration} color={COLORS.generation} sub="Faithfulness, relevance & BLEU/ROUGE" />
        <StatCard label="Avg RAG Score" value={avgRAG} color={COLORS.rag} sub="Combined pipeline performance" />
        <StatCard label="Avg Semantic Similarity" value={avgSemantic} color={COLORS.semantic} sub="Answer vs. ground truth alignment" />
      </div>

      {/* Per-question bar chart */}
      <div className="eval-chart-card">
        <h3 className="eval-chart-title">Per-Question Scores</h3>
        <ResponsiveContainer width="100%" height={260}>
          <BarChart data={perQuestion} margin={{ top: 8, right: 20, left: -10, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.07)" />
            <XAxis dataKey="name" tick={{ fontSize: 11, fill: "#9ca3af" }} />
            <YAxis domain={[0, 1]} tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} tick={{ fontSize: 11, fill: "#9ca3af" }} />
            <Tooltip content={<CustomTooltip />} />
            <Legend wrapperStyle={{ fontSize: 12, color: "#d1d5db" }} />
            <Bar dataKey="Retrieval" fill={COLORS.retrieval} radius={[3, 3, 0, 0]} />
            <Bar dataKey="Generation" fill={COLORS.generation} radius={[3, 3, 0, 0]} />
            <Bar dataKey="RAG Score" fill={COLORS.rag} radius={[3, 3, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </div>

      <div className="eval-charts-row">
        {/* Radar chart */}
        <div className="eval-chart-card eval-chart-half">
          <h3 className="eval-chart-title">Metric Radar</h3>
          <ResponsiveContainer width="100%" height={260}>
            <RadarChart data={radarData}>
              <PolarGrid stroke="rgba(255,255,255,0.1)" />
              <PolarAngleAxis dataKey="metric" tick={{ fontSize: 11, fill: "#9ca3af" }} />
              <PolarRadiusAxis angle={30} domain={[0, 1]} tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} tick={{ fontSize: 10, fill: "#6b7280" }} />
              <Radar name="Average" dataKey="value" stroke={COLORS.rag} fill={COLORS.rag} fillOpacity={0.25} />
            </RadarChart>
          </ResponsiveContainer>
        </div>

        {/* Distribution histogram */}
        <div className="eval-chart-card eval-chart-half">
          <h3 className="eval-chart-title">RAG Score Distribution</h3>
          <ResponsiveContainer width="100%" height={260}>
            <BarChart data={distributionData} margin={{ top: 8, right: 10, left: -20, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.07)" />
              <XAxis dataKey="range" tick={{ fontSize: 10, fill: "#9ca3af" }} />
              <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: "#9ca3af" }} />
              <Tooltip formatter={(v) => [`${v} questions`, "Count"]} />
              <Bar dataKey="count" radius={[4, 4, 0, 0]}>
                {distributionData?.map((entry, index) => {
                  const midpoint = (index + 0.5) / 10;
                  const color =
                    midpoint >= 0.75
                      ? COLORS.good
                      : midpoint >= 0.5
                      ? COLORS.medium
                      : COLORS.bad;
                  return <Cell key={index} fill={color} />;
                })}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Best / Worst */}
      <div className="eval-charts-row">
        {[{ label: "🏆 Best Question", data: bestQ, cls: "best" }, { label: "⚠️ Worst Question", data: worstQ, cls: "worst" }].map(
          ({ label, data, cls }) =>
            data ? (
              <div key={cls} className={`eval-bw-card eval-bw-${cls}`}>
                <p className="eval-bw-label">{label}</p>
                <p className="eval-bw-question">{data.question}</p>
                <p className="eval-bw-score">
                  RAG Score:{" "}
                  <strong>{data.scores?.rag_score != null ? `${(data.scores.rag_score * 100).toFixed(1)}%` : "N/A"}</strong>
                </p>
              </div>
            ) : null
        )}
      </div>
    </div>
  );
}
