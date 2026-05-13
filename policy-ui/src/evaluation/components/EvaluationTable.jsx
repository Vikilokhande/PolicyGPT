import { useMemo, useState } from "react";
import {
  AlertTriangle,
  ChevronDown,
  ChevronUp,
  ChevronsUpDown,
  Search,
  Filter,
} from "lucide-react";

function scoreClass(val) {
  if (val == null) return "";
  if (val >= 0.75) return "score-good";
  if (val >= 0.5) return "score-medium";
  return "score-bad";
}

function ScoreBadge({ value }) {
  if (value == null) return <span className="eval-score-na">N/A</span>;
  return (
    <span className={`eval-score-badge ${scoreClass(value)}`}>
      {(value * 100).toFixed(1)}%
    </span>
  );
}

function SortIcon({ col, sortCol, sortDir }) {
  if (sortCol !== col) return <ChevronsUpDown size={13} className="sort-icon-inactive" />;
  return sortDir === "asc" ? <ChevronUp size={13} /> : <ChevronDown size={13} />;
}

const COLS = [
  { key: "question", label: "Question" },
  { key: "generated_answer", label: "Generated Answer" },
  { key: "ground_truth", label: "Ground Truth" },
  { key: "retrieval_score", label: "Retrieval ↑" },
  { key: "generation_score", label: "Generation ↑" },
  { key: "semantic_similarity", label: "Similarity ↑" },
  { key: "rag_score", label: "RAG Score ↑" },
];

export default function EvaluationTable({ results, onRowClick }) {
  const [sortCol, setSortCol] = useState("rag_score");
  const [sortDir, setSortDir] = useState("desc");
  const [search, setSearch] = useState("");
  const [filterFailed, setFilterFailed] = useState(false);

  const handleSort = (col) => {
    if (sortCol === col) setSortDir((d) => (d === "asc" ? "desc" : "asc"));
    else {
      setSortCol(col);
      setSortDir("desc");
    }
  };

  const flatResults = useMemo(() => {
    return results.map((r) => ({
      ...r,
      retrieval_score: r.scores?.retrieval_score ?? null,
      generation_score: r.scores?.generation_score ?? null,
      semantic_similarity: r.overall?.semantic_similarity ?? null,
      rag_score: r.scores?.rag_score ?? null,
      answer_coverage: r.overall?.answer_coverage ?? null,
      is_failed:
        (r.scores?.generation_score ?? 1) < 0.6 ||
        (r.overall?.semantic_similarity ?? 1) < 0.7 ||
        (r.overall?.answer_coverage ?? 1) === 0 ||
        !!r.error,
    }));
  }, [results]);

  const displayed = useMemo(() => {
    let rows = filterFailed ? flatResults.filter((r) => r.is_failed) : flatResults;
    if (search.trim()) {
      const q = search.trim().toLowerCase();
      rows = rows.filter(
        (r) =>
          r.question?.toLowerCase().includes(q) ||
          r.generated_answer?.toLowerCase().includes(q)
      );
    }
    rows = [...rows].sort((a, b) => {
      const aVal = a[sortCol] ?? -Infinity;
      const bVal = b[sortCol] ?? -Infinity;
      if (typeof aVal === "string") {
        return sortDir === "asc"
          ? aVal.localeCompare(bVal)
          : bVal.localeCompare(aVal);
      }
      return sortDir === "asc" ? aVal - bVal : bVal - aVal;
    });
    return rows;
  }, [flatResults, sortCol, sortDir, search, filterFailed]);

  return (
    <div className="eval-table-wrapper">
      {/* Controls bar */}
      <div className="eval-table-controls">
        <div className="eval-search-box">
          <Search size={15} />
          <input
            type="text"
            placeholder="Search questions or answers…"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            className="eval-search-input"
            id="eval-search"
          />
        </div>
        <button
          id="eval-filter-failed"
          className={`eval-filter-btn${filterFailed ? " active" : ""}`}
          onClick={() => setFilterFailed((v) => !v)}
        >
          <AlertTriangle size={15} />
          {filterFailed ? "Show All" : "Failed Only"}
        </button>
        <span className="eval-row-count">{displayed.length} rows</span>
      </div>

      {/* Table */}
      <div className="eval-table-scroll">
        <table className="eval-table">
          <thead>
            <tr>
              <th className="eval-th eval-th-num">#</th>
              {COLS.map((c) => (
                <th
                  key={c.key}
                  className={`eval-th sortable${sortCol === c.key ? " sorted" : ""}`}
                  onClick={() => handleSort(c.key)}
                >
                  <span>{c.label}</span>
                  <SortIcon col={c.key} sortCol={sortCol} sortDir={sortDir} />
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {displayed.length === 0 && (
              <tr>
                <td colSpan={COLS.length + 1} className="eval-td eval-td-empty">
                  No results to display.
                </td>
              </tr>
            )}
            {displayed.map((row, i) => (
              <tr
                key={i}
                className={`eval-tr${row.is_failed ? " eval-tr-failed" : ""}`}
                onClick={() => onRowClick?.(row)}
                title="Click for details"
              >
                <td className="eval-td eval-td-num">{i + 1}</td>
                <td className="eval-td eval-td-text">
                  <span className="eval-cell-clamp">{row.question}</span>
                  {row.error && (
                    <span className="eval-error-tag">⚠ {row.error}</span>
                  )}
                  {row.is_failed && !row.error && (
                    <AlertTriangle size={13} className="eval-warn-icon" />
                  )}
                </td>
                <td className="eval-td eval-td-text">
                  <span className="eval-cell-clamp">
                    {row.generated_answer || <em className="eval-na">—</em>}
                  </span>
                </td>
                <td className="eval-td eval-td-text">
                  <span className="eval-cell-clamp">{row.ground_truth}</span>
                </td>
                <td className="eval-td eval-td-score">
                  <ScoreBadge value={row.retrieval_score} />
                </td>
                <td className="eval-td eval-td-score">
                  <ScoreBadge value={row.generation_score} />
                </td>
                <td className="eval-td eval-td-score">
                  <ScoreBadge value={row.semantic_similarity} />
                </td>
                <td className="eval-td eval-td-score">
                  <ScoreBadge value={row.rag_score} />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
