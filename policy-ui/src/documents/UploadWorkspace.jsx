import { useCallback, useRef, useState } from "react";
import { FileText, FileUp, LoaderCircle, Sparkles, UploadCloud, X } from "lucide-react";
import GlassCard from "../cards/GlassCard";
import { getPolicyErrorMessage, summarizeDocument, uploadPolicyFileWithProgress } from "../services/policyService";
import StatusBadge from "../ui/StatusBadge";

function formatBytes(bytes) {
  if (!bytes) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export default function UploadWorkspace({ title, description, onUploadSuccess, onToast }) {
  const [uploadFile, setUploadFile] = useState(null);
  const [summaryFile, setSummaryFile] = useState(null);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [uploading, setUploading] = useState(false);
  const [processingState, setProcessingState] = useState("idle");
  const [summary, setSummary] = useState("");
  const [summarying, setSummarying] = useState(false);
  const [isDragOver, setIsDragOver] = useState(false);
  const fileInputRef = useRef(null);

  const handleUpload = async (event) => {
    event.preventDefault();

    if (!uploadFile || uploading) {
      return;
    }

    setUploading(true);
    setProcessingState("uploading");
    setUploadProgress(0);

    try {
      const response = await uploadPolicyFileWithProgress(uploadFile, setUploadProgress);
      setProcessingState("processing");
      onUploadSuccess(response);
      onToast?.({
        type: "success",
        message: `${response.filename} uploaded and queued for embedding.`,
      });
      setUploadFile(null);
      setUploadProgress(0);
    } catch (error) {
      setProcessingState("failed");
      onToast?.({
        type: "error",
        message: getPolicyErrorMessage(error, "Upload failed."),
      });
    } finally {
      setUploading(false);
    }
  };

  const handleSummary = async (event) => {
    event.preventDefault();

    if (!summaryFile || summarying) {
      return;
    }

    setSummarying(true);
    setSummary("");

    try {
      const response = await summarizeDocument(summaryFile);
      setSummary(response.summary || "");
    } catch (error) {
      onToast?.({
        type: "error",
        message: getPolicyErrorMessage(error, "Summary generation failed."),
      });
    } finally {
      setSummarying(false);
    }
  };

  const handleDragOver = useCallback((event) => {
    event.preventDefault();
    setIsDragOver(true);
  }, []);

  const handleDragLeave = useCallback(() => {
    setIsDragOver(false);
  }, []);

  const handleDrop = useCallback((event) => {
    event.preventDefault();
    setIsDragOver(false);
    const file = event.dataTransfer.files?.[0];

    if (file && (file.type === "application/pdf" || file.name.endsWith(".pdf"))) {
      setUploadFile(file);
      setProcessingState("idle");
    } else if (file) {
      onToast?.({ type: "error", message: "Only PDF files are supported." });
    }
  }, [onToast]);

  return (
    <div className="portalSectionStack">
      <GlassCard eyebrow="Ingestion" title={title} description={description} accent>
        <form className="uploadWorkspace" onSubmit={handleUpload}>
          {/* Drop zone */}
          <div
            className={`uploadDropzoneDockTalk ${isDragOver ? "dragOver" : ""}`}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
            onClick={() => fileInputRef.current?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => e.key === "Enter" && fileInputRef.current?.click()}
            aria-label="Upload zone: click or drag a PDF here"
          >
            <UploadCloud
              size={30}
              style={{
                color: isDragOver ? "var(--blue)" : "var(--text-muted)",
                transition: "color 0.2s ease",
              }}
            />
            <strong>{isDragOver ? "Drop the PDF here" : "Drag & drop or click to browse"}</strong>
            <span>Supports PDF files · Files go to Supabase then auto-embed</span>
            <input
              ref={fileInputRef}
              type="file"
              accept="application/pdf"
              onChange={(event) => {
                setUploadFile(event.target.files?.[0] || null);
                setProcessingState("idle");
              }}
              style={{ display: "none" }}
              aria-hidden="true"
            />
          </div>

          {/* File preview */}
          {uploadFile && (
            <div className="uploadFilePreview">
              <div className="uploadFilePreviewIcon">
                <FileText size={18} />
              </div>
              <div className="uploadFilePreviewInfo">
                <strong>{uploadFile.name}</strong>
                <span>{formatBytes(uploadFile.size)}</span>
              </div>
              <button
                type="button"
                onClick={() => { setUploadFile(null); setProcessingState("idle"); }}
                style={{
                  display: "grid",
                  placeItems: "center",
                  width: 28,
                  height: 28,
                  borderRadius: 7,
                  border: "none",
                  background: "rgba(148,163,184,0.10)",
                  color: "var(--text-muted)",
                  cursor: "pointer",
                  flexShrink: 0,
                }}
                title="Remove file"
              >
                <X size={14} />
              </button>
            </div>
          )}

          {/* Progress */}
          {uploading && (
            <div>
              <div className="progressLabel">
                <span>Uploading…</span>
                <span>{uploadProgress}%</span>
              </div>
              <div className="progressRail">
                <div className="progressRailFill" style={{ width: `${uploadProgress}%` }} />
              </div>
            </div>
          )}

          {/* Actions */}
          <div className="uploadActionsRow">
            <button type="submit" className="primaryActionButton" disabled={!uploadFile || uploading}>
              {uploading ? <LoaderCircle size={15} className="spin" /> : <FileUp size={15} />}
              {uploading ? "Uploading…" : "Upload PDF"}
            </button>
            <StatusBadge
              status={
                processingState === "embedded"
                  ? "embedded"
                  : processingState === "failed"
                    ? "failed"
                    : "processing"
              }
            >
              {processingState === "idle" ? "Ready" : processingState}
            </StatusBadge>
          </div>
        </form>
      </GlassCard>

      {/* Quick summary */}
      <GlassCard
        eyebrow="Temporary processing"
        title="Quick summary"
        description="Use the backend summary endpoint for rapid document reviews."
      >
        <form className="summaryForm" onSubmit={handleSummary}>
          <label className="inlineFileField">
            <span>{summaryFile ? summaryFile.name : "Select a PDF to summarize"}</span>
            <input
              type="file"
              accept="application/pdf"
              onChange={(event) => setSummaryFile(event.target.files?.[0] || null)}
            />
          </label>
          <button type="submit" className="secondaryActionButton" disabled={!summaryFile || summarying}>
            <Sparkles size={15} />
            {summarying ? "Summarizing…" : "Generate summary"}
          </button>
        </form>

        {summary ? <div className="summaryPanel">{summary}</div> : null}
      </GlassCard>
    </div>
  );
}
