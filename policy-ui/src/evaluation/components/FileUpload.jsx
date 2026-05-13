import { useCallback, useRef, useState } from "react";
import { Upload, FileJson, CheckCircle, XCircle, ChevronDown, ChevronUp } from "lucide-react";

export default function FileUpload({ onQuestionsLoaded }) {
  const [isDragging, setIsDragging] = useState(false);
  const [fileName, setFileName] = useState(null);
  const [error, setError] = useState(null);
  const [questions, setQuestions] = useState([]);
  const [showPreview, setShowPreview] = useState(false);
  const inputRef = useRef(null);

  const normalizeQuestionItem = useCallback((item) => {
    if (typeof item !== "object" || item === null) {
      throw new Error("Each item must be a JSON object.");
    }

    const question = String(item.question || "").trim();
    const groundTruth = String(
      item.ground_truth ??
        item.groundTruth ??
        item.expected_answer ??
        item.expectedAnswer ??
        ""
    ).trim();

    if (!question) {
      throw new Error('Each item must include a non-empty "question" field.');
    }
    if (!groundTruth) {
      throw new Error(
        'Each item must include "ground_truth" or "groundTruth".'
      );
    }

    return {
      ...item,
      question,
      ground_truth: groundTruth,
      scope: String(item.scope || "all").trim(),
      mode: String(item.mode || "").trim(),
      document_id: String(item.document_id ?? item.documentId ?? "").trim(),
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
  }, []);

  const parseFile = useCallback(
    (file) => {
      if (!file) return;
      if (!file.name.endsWith(".json")) {
        setError("Only .json files are supported.");
        return;
      }
      const reader = new FileReader();
      reader.onload = (e) => {
        try {
          const parsed = JSON.parse(e.target.result);
          if (!Array.isArray(parsed)) throw new Error("Root must be a JSON array.");
          if (parsed.length === 0) throw new Error("File contains no questions.");
          const normalizedQuestions = parsed.map(normalizeQuestionItem);
          setError(null);
          setFileName(file.name);
          setQuestions(normalizedQuestions);
          onQuestionsLoaded(normalizedQuestions);
        } catch (err) {
          setError(err.message);
          setFileName(null);
          setQuestions([]);
        }
      };
      reader.readAsText(file);
    },
    [normalizeQuestionItem, onQuestionsLoaded]
  );

  const handleDrop = useCallback(
    (e) => {
      e.preventDefault();
      setIsDragging(false);
      const file = e.dataTransfer.files[0];
      parseFile(file);
    },
    [parseFile]
  );

  const handleDragOver = (e) => {
    e.preventDefault();
    setIsDragging(true);
  };
  const handleDragLeave = () => setIsDragging(false);

  const handleChange = (e) => parseFile(e.target.files[0]);

  return (
    <div className="eval-file-upload-wrapper">
      {/* Drop zone */}
      <div
        className={`eval-dropzone${isDragging ? " dragging" : ""}${error ? " has-error" : ""}${fileName ? " has-file" : ""}`}
        onDrop={handleDrop}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onClick={() => inputRef.current?.click()}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".json"
          style={{ display: "none" }}
          onChange={handleChange}
          id="eval-file-input"
        />
        {fileName ? (
          <div className="eval-dropzone-success">
            <CheckCircle size={36} className="eval-icon-success" />
            <p className="eval-dropzone-filename">{fileName}</p>
            <p className="eval-dropzone-count">{questions.length} questions loaded</p>
            <span className="eval-dropzone-hint">Click to replace</span>
          </div>
        ) : (
          <div className="eval-dropzone-empty">
            {error ? (
              <XCircle size={36} className="eval-icon-error" />
            ) : (
              <Upload size={36} className="eval-icon-upload" />
            )}
            <p className="eval-dropzone-label">
              {error ? error : "Drop your JSON file here, or click to browse"}
            </p>
            <p className="eval-dropzone-format">
              Format: <code>{"[{\"question\": \"...\", \"ground_truth\": \"...\", \"scope\": \"my-document\", \"document_id\": \"42\"}]"}</code>
            </p>
          </div>
        )}
      </div>

      {/* Preview */}
      {questions.length > 0 && (
        <div className="eval-preview-panel">
          <button
            className="eval-preview-toggle"
            onClick={() => setShowPreview((v) => !v)}
          >
            <FileJson size={16} />
            <span>Preview ({questions.length} questions)</span>
            {showPreview ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
          </button>
          {showPreview && (
            <div className="eval-preview-list">
              {questions.slice(0, 10).map((q, i) => (
                <div key={i} className="eval-preview-item">
                  <span className="eval-preview-index">Q{i + 1}</span>
                  <div>
                    <p className="eval-preview-question">{q.question}</p>
                    <p className="eval-preview-truth">Truth: {q.ground_truth}</p>
                  </div>
                </div>
              ))}
              {questions.length > 10 && (
                <p className="eval-preview-more">…and {questions.length - 10} more</p>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
