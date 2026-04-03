import { useState } from "react";
import {
  getPolicyErrorMessage,
  summarizeDocument,
  uploadPolicyFileWithProgress,
} from "../services/policyService";
import IconButton from "../ui/IconButton";

export default function DocumentsMenu({
  documents,
  onUploadSuccess,
  onRemoveDocument,
  onToast,
}) {
  const [uploadFile, setUploadFile] = useState(null);
  const [summaryFile, setSummaryFile] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [summarying, setSummarying] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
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
      onUploadSuccess(response);
      onToast?.({
        type: "success",
        message: `${response.filename} uploaded and indexed.`,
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
        message: getPolicyErrorMessage(error, "Summary failed."),
      });
    } finally {
      setSummarying(false);
    }
  };

  return (
    <div className="menuSectionStack">
      <section className="menuSection">
        <h3>Upload document</h3>
        <p>Send a PDF through the existing indexing flow.</p>
        <form className="menuForm" onSubmit={handleUpload}>
          <label className="menuFileField">
            <span>{uploadFile ? uploadFile.name : "Choose PDF"}</span>
            <input
              type="file"
              accept="application/pdf"
              onChange={(event) => setUploadFile(event.target.files?.[0] || null)}
            />
          </label>
          <button type="submit" className="menuPrimaryButton" disabled={!uploadFile || uploading}>
            {uploading ? "Uploading..." : "Upload"}
          </button>
          <div className="menuProgressTrack">
            <div className="menuProgressBar" style={{ width: `${uploadProgress}%` }} />
          </div>
        </form>
      </section>

      <section className="menuSection">
        <h3>Document list</h3>
        <p>Recent uploads and referenced policy sources.</p>
        <div className="documentMiniList">
          {!documents.length ? (
            <div className="emptyMiniState">
              <strong>No documents yet</strong>
              <p>Upload a PDF or ask a question to populate this list.</p>
            </div>
          ) : null}

          {documents.map((document) => (
            <div key={document.id} className="documentMiniItem">
              <div>
                <strong>{document.name}</strong>
                <span>
                  {document.origin === "upload" ? "Uploaded" : "Referenced"}
                  {document.pageNumber ? ` · Page ${document.pageNumber}` : ""}
                </span>
              </div>
              <IconButton
                icon="delete"
                label="Remove document"
                compact
                quiet
                onClick={() => onRemoveDocument(document.id)}
              />
            </div>
          ))}
        </div>
      </section>

      <section className="menuSection">
        <h3>Quick summary</h3>
        <p>Summarize a temporary PDF without indexing it.</p>
        <form className="menuForm" onSubmit={handleSummary}>
          <label className="menuFileField">
            <span>{summaryFile ? summaryFile.name : "Choose PDF"}</span>
            <input
              type="file"
              accept="application/pdf"
              onChange={(event) => setSummaryFile(event.target.files?.[0] || null)}
            />
          </label>
          <button
            type="submit"
            className="menuSecondaryButton"
            disabled={!summaryFile || summarying}
          >
            {summarying ? "Summarizing..." : "Summarize"}
          </button>
        </form>

        {summary ? <div className="summaryMiniCard">{summary}</div> : null}
      </section>
    </div>
  );
}
