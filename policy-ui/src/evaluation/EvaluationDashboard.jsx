import { useCallback, useState } from "react";
import FileUpload from "./components/FileUpload";
import EvaluationTable from "./components/EvaluationTable";
import MetricsCharts from "./components/MetricsCharts";
import QuestionDetailModal from "./components/QuestionDetailModal";
import {
  evaluateBatch,
  resultsToCSV,
  downloadFile,
  clearEvaluationCache,
} from "../services/evaluateService";
import {
  BarChart2,
  Download,
  Play,
  RefreshCw,
  Layers,
  AlertTriangle,
  Clock,
  CheckCircle2,
  XCircle,
} from "lucide-react";
import "./EvaluationDashboard.css";

// ─── Evaluation status constants ─────────────────────────────────────────────
const STATUS = {
  IDLE: "idle",
  RUNNING: "running",
  DONE: "done",
  ERROR: "error",
};

function ProgressBar({ completed, total }) {
  const pct = total > 0 ? Math.round((completed / total) * 100) : 0;
  return (
    <div className="eval-progress-wrapper">
      <div className="eval-progress-bar">
        <div className="eval-progress-fill" style={{ width: `${pct}%` }} />
      </div>
      <span className="eval-progress-label">
        {completed} / {total} ({pct}%)
      </span>
    </div>
  );
}

function SummaryBanner({ results }) {
  if (!results?.length) return null;

  const total = results.length;
  const failed = results.filter(
    (r) =>
      r.error ||
      (r.scores?.generation_score ?? 1) < 0.6 ||
      (r.overall?.semantic_similarity ?? 1) < 0.7 ||
      (r.overall?.answer_coverage ?? 1) === 0
  ).length;
  const avgRag =
    results.reduce((s, r) => s + (r.scores?.rag_score ?? 0), 0) / total;
  const avgLatency =
    results.reduce((s, r) => s + (r.latency_ms ?? 0), 0) / total;

  return (
    <div className="eval-summary-banner">
      <div className="eval-summary-item">
        <Layers size={18} className="eval-summary-icon" />
        <span>
          <strong>{total}</strong> questions
        </span>
      </div>
      <div className="eval-summary-item">
        <BarChart2 size={18} className="eval-summary-icon" />
        <span>
          Avg RAG: <strong>{(avgRag * 100).toFixed(1)}%</strong>
        </span>
      </div>
      <div className="eval-summary-item">
        <Clock size={18} className="eval-summary-icon" />
        <span>
          Avg latency: <strong>{Math.round(avgLatency)}ms</strong>
        </span>
      </div>
      {failed > 0 ? (
        <div className="eval-summary-item eval-summary-failed">
          <AlertTriangle size={18} />
          <span>
            <strong>{failed}</strong> failed
          </span>
        </div>
      ) : (
        <div className="eval-summary-item eval-summary-pass">
          <CheckCircle2 size={18} />
          <span>All passed</span>
        </div>
      )}
    </div>
  );
}

export default function EvaluationDashboard() {
  const [questions, setQuestions] = useState([]);
  const [results, setResults] = useState([]);
  const [status, setStatus] = useState(STATUS.IDLE);
  const [progress, setProgress] = useState({ completed: 0, total: 0 });
  const [activeTab, setActiveTab] = useState("table"); // "table" | "charts"
  const [selectedResult, setSelectedResult] = useState(null);
  const [runError, setRunError] = useState(null);

  const handleQuestionsLoaded = useCallback((qs) => {
    setQuestions(qs);
    setResults([]);
    setStatus(STATUS.IDLE);
    setProgress({ completed: 0, total: 0 });
    setRunError(null);
  }, []);

  const handleRunEvaluation = async () => {
    if (!questions.length) return;
    setResults([]);
    setStatus(STATUS.RUNNING);
    setRunError(null);
    setProgress({ completed: 0, total: questions.length });

    try {
      const res = await evaluateBatch(questions, {
        concurrency: 4,
        onProgress: (completed, total) => {
          setProgress({ completed, total });
        },
      });
      setResults(res);
      setStatus(STATUS.DONE);
    } catch (err) {
      setRunError(err?.message || "Evaluation failed unexpectedly.");
      setStatus(STATUS.ERROR);
    }
  };

  const handleReset = () => {
    clearEvaluationCache();
    setQuestions([]);
    setResults([]);
    setStatus(STATUS.IDLE);
    setProgress({ completed: 0, total: 0 });
    setRunError(null);
  };

  const handleExportJSON = () => {
    downloadFile(JSON.stringify(results, null, 2), "evaluation_results.json", "application/json");
  };

  const handleExportCSV = () => {
    downloadFile(resultsToCSV(results), "evaluation_results.csv", "text/csv");
  };

  const isRunning = status === STATUS.RUNNING;
  const hasDone = status === STATUS.DONE || (status === STATUS.RUNNING && results.length > 0);

  return (
    <div className="eval-dashboard">
      {/* ── Page Header ── */}
      <header className="eval-header">
        <div className="eval-header-left">
          <BarChart2 size={28} className="eval-header-icon" />
          <div>
            <h1 className="eval-header-title">RAG Evaluation Dashboard</h1>
            <p className="eval-header-sub">
              Upload test questions · run evaluation · analyse metrics
            </p>
          </div>
        </div>
        <div className="eval-header-actions">
          {results.length > 0 && (
            <>
              <button className="eval-btn eval-btn-secondary" id="eval-export-csv" onClick={handleExportCSV}>
                <Download size={15} /> CSV
              </button>
              <button className="eval-btn eval-btn-secondary" id="eval-export-json" onClick={handleExportJSON}>
                <Download size={15} /> JSON
              </button>
            </>
          )}
          <button className="eval-btn eval-btn-ghost" id="eval-reset" onClick={handleReset} title="Clear everything">
            <RefreshCw size={15} /> Reset
          </button>
        </div>
      </header>

      {/* ── Upload + Run row ── */}
      <div className="eval-upload-run-row">
        <div className="eval-upload-col">
          <FileUpload onQuestionsLoaded={handleQuestionsLoaded} />
        </div>

        <div className="eval-run-col">
          <button
            className="eval-run-btn"
            id="eval-run"
            onClick={handleRunEvaluation}
            disabled={isRunning || !questions.length}
          >
            {isRunning ? (
              <>
                <span className="eval-spinner" />
                Evaluating…
              </>
            ) : (
              <>
                <Play size={18} />
                Run Evaluation
              </>
            )}
          </button>

          {isRunning && (
            <ProgressBar completed={progress.completed} total={progress.total} />
          )}

          {status === STATUS.DONE && (
            <div className="eval-run-status eval-run-status-done">
              <CheckCircle2 size={16} /> Evaluation complete
            </div>
          )}

          {status === STATUS.ERROR && (
            <div className="eval-run-status eval-run-status-error">
              <XCircle size={16} /> {runError}
            </div>
          )}

          {questions.length > 0 && status === STATUS.IDLE && (
            <p className="eval-run-hint">{questions.length} questions ready</p>
          )}
        </div>
      </div>

      {/* ── Summary banner ── */}
      {results.length > 0 && <SummaryBanner results={results} />}

      {/* ── Results area ── */}
      {results.length > 0 && (
        <div className="eval-results-area">
          {/* Tab switcher */}
          <div className="eval-tabs">
            <button
              id="eval-tab-table"
              className={`eval-tab${activeTab === "table" ? " active" : ""}`}
              onClick={() => setActiveTab("table")}
            >
              Results Table
            </button>
            <button
              id="eval-tab-charts"
              className={`eval-tab${activeTab === "charts" ? " active" : ""}`}
              onClick={() => setActiveTab("charts")}
            >
              Metrics Charts
            </button>
          </div>

          {activeTab === "table" && (
            <EvaluationTable
              results={results}
              onRowClick={setSelectedResult}
            />
          )}

          {activeTab === "charts" && <MetricsCharts results={results} />}
        </div>
      )}

      {/* ── Question detail modal ── */}
      {selectedResult && (
        <QuestionDetailModal
          result={selectedResult}
          onClose={() => setSelectedResult(null)}
        />
      )}
    </div>
  );
}
