import { FileUp, LoaderCircle, Sparkles, UploadCloud } from "lucide-react";
import { useState } from "react";
import GlassCard from "../cards/GlassCard";
import { getPolicyErrorMessage, summarizeDocument, uploadPolicyFileWithProgress } from "../services/policyService";
import StatusBadge from "../ui/StatusBadge";

export default function UploadWorkspace({
  title,
  description,
  onUploadSuccess,
  onToast,
}) {
  const [uploadFile, setUploadFile] = useState(null);
  const [summaryFile, setSummaryFile] = useState(null);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [uploading, setUploading] = useState(false);
  const [processingState, setProcessingState] = useState("idle");
  const [summary, setSummary] = useState("");
  const [summarying, setSummarying] = useState(false);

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

  return (
    <div className="portalSectionStack">
      <GlassCard eyebrow="Ingestion" title={title} description={description}>
        <form className="uploadWorkspace" onSubmit={handleUpload}>
          <label className="uploadDropzoneDockTalk">
            <UploadCloud size={26} />
            <strong>{uploadFile ? uploadFile.name : "Drag in a PDF or browse to upload"}</strong>
            <span>Files land in Supabase, then move through embedding automatically.</span>
            <input
              type="file"
              accept="application/pdf"
              onChange={(event) => setUploadFile(event.target.files?.[0] || null)}
            />
          </label>

          <div className="uploadActionsRow">
            <button type="submit" className="primaryActionButton" disabled={!uploadFile || uploading}>
              {uploading ? <LoaderCircle size={16} className="spin" /> : <FileUp size={16} />}
              {uploading ? "Uploading..." : "Upload PDF"}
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

          <div className="progressRail">
            <div className="progressRailFill" style={{ width: `${uploadProgress}%` }} />
          </div>
        </form>
      </GlassCard>

      <GlassCard
        eyebrow="Temporary processing"
        title="Quick summary"
        description="Use the same backend summary endpoint for rapid document reviews."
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
            <Sparkles size={16} />
            {summarying ? "Summarizing..." : "Generate summary"}
          </button>
        </form>

        {summary ? <div className="summaryPanel">{summary}</div> : null}
      </GlassCard>
    </div>
  );
}
