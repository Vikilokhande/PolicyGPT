import { useState } from "react";
import {
  getPolicyErrorMessage,
  summarizeDocument,
  uploadPolicyFileWithProgress,
} from "../services/policyService";

export default function UploadPanel({ onUploadSuccess, onToast }) {
  const [uploadFile, setUploadFile] = useState(null);
  const [summaryFile, setSummaryFile] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [summaryLoading, setSummaryLoading] = useState(false);
  const [summary, setSummary] = useState("");

  const handleUpload = async (event) => {
    event.preventDefault();

    if (!uploadFile || uploading) {
      return;
    }

    setUploading(true);
    setUploadProgress(0);

    try {
      const response = await uploadPolicyFileWithProgress(uploadFile, setUploadProgress);
      onUploadSuccess?.(response, uploadFile);
      onToast?.({
        type: "success",
        message: `${response.filename} uploaded and indexed successfully.`,
      });
      setUploadFile(null);
      setUploadProgress(100);
    } catch (error) {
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

    if (!summaryFile || summaryLoading) {
      return;
    }

    setSummaryLoading(true);
    setSummary("");

    try {
      const response = await summarizeDocument(summaryFile);
      setSummary(response.summary || "");
    } catch (error) {
      onToast?.({
        type: "error",
        message: getPolicyErrorMessage(error, "Summary failed."),
      });
    } finally {
      setSummaryLoading(false);
    }
  };

  return (
    <div className="toolsStack">
      <section className="toolCard">
        <div className="toolCardHeader">
          <div>
            <h2>Upload policy</h2>
            <p>Send a PDF through the existing indexing pipeline.</p>
          </div>
        </div>

        <form className="toolForm" onSubmit={handleUpload}>
          <label className="fileField">
            <span>{uploadFile ? uploadFile.name : "Choose a PDF file"}</span>
            <input
              type="file"
              accept="application/pdf"
              onChange={(event) => setUploadFile(event.target.files?.[0] || null)}
            />
          </label>

          <button type="submit" className="primaryButton" disabled={!uploadFile || uploading}>
            {uploading ? "Uploading..." : "Upload Policy"}
          </button>

          <div className="progressTrack" aria-hidden={!uploading && uploadProgress === 0}>
            <div
              className="progressBar"
              style={{ width: `${uploading ? uploadProgress : 0}%` }}
            />
          </div>
          <small className="mutedText">
            {uploading ? `Uploading ${uploadProgress}%` : "Indexed documents remain available for queries."}
          </small>
        </form>
      </section>

      <section className="toolCard">
        <div className="toolCardHeader">
          <div>
            <h2>Document summary</h2>
            <p>Summarize a temporary PDF without changing the indexed library.</p>
          </div>
        </div>

        <form className="toolForm" onSubmit={handleSummary}>
          <label className="fileField">
            <span>{summaryFile ? summaryFile.name : "Choose a PDF file"}</span>
            <input
              type="file"
              accept="application/pdf"
              onChange={(event) => setSummaryFile(event.target.files?.[0] || null)}
            />
          </label>

          <button
            type="submit"
            className="secondaryButton"
            disabled={!summaryFile || summaryLoading}
          >
            {summaryLoading ? "Summarizing..." : "Summarize"}
          </button>
        </form>

        {summary ? <div className="summaryCard">{summary}</div> : null}
      </section>
    </div>
  );
}
