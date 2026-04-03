import { useState } from "react";
import { LoaderCircle, UploadCloud } from "lucide-react";
import UploadDropzone from "../upload/UploadDropzone";
import { uploadDocumentWithProgress } from "../services/documentService";

export default function EmployeeUpload({ onUploadComplete }) {
  const [file, setFile] = useState(null);
  const [progress, setProgress] = useState(0);
  const [stage, setStage] = useState({ stage: "idle", label: "Ready", progress: 0 });
  const [error, setError] = useState("");
  const [uploading, setUploading] = useState(false);

  async function handleUpload() {
    if (!file || uploading) {
      return;
    }

    setUploading(true);
    setError("");

    try {
      const result = await uploadDocumentWithProgress({
        file,
        mode: "employee",
        onProgress: setProgress,
        onStageChange: setStage,
      });

      onUploadComplete(result.document);
      setFile(null);
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setUploading(false);
    }
  }

  return (
    <div className="compactCenterPage">
      <section className="glassPanel uploadPanelCompact">
        <div className="sectionHeading sectionHeadingCompact">
          <div>
            <h3>Upload PDF</h3>
            <p>Drag a file in, upload it, then return to chat.</p>
          </div>
        </div>

        <UploadDropzone file={file} onFileSelect={setFile} />

        <div className="uploadMeta">
          <div className="progressBar">
            <span style={{ width: `${progress}%` }} />
          </div>
          <div className="uploadStatusRow">
            {["Uploading", "Extracting text", "Generating embeddings", "Ready"].map((label) => (
              <div
                key={label}
                className={`stepBadge ${stage.label === label ? "stepBadgeActive" : ""}`}
              >
                {label}
              </div>
            ))}
          </div>
        </div>

        {error ? <div className="errorBanner">{error}</div> : null}

        <div className="buttonRow">
          <button type="button" className="primaryButton" onClick={handleUpload} disabled={!file || uploading}>
            {uploading ? <LoaderCircle size={16} className="spin" /> : <UploadCloud size={16} />}
            {uploading ? stage.label : "Upload PDF"}
          </button>
          <span className="helperText">
            {file ? `${progress}% complete` : "PDF only"}
          </span>
        </div>
      </section>
    </div>
  );
}
