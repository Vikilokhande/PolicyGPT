import { useCallback, useEffect, useRef, useState } from "react";
import { LoaderCircle, UploadCloud } from "lucide-react";
import UploadDropzone from "../upload/UploadDropzone";
import { uploadDocumentWithProgress } from "../services/documentService";

export default function EmployeeUpload({
  onUploadComplete,
  role = "employee",
  title = "Upload PDF",
  description = "Drag a file in, upload it, then return to chat.",
  initialFile = null,
  autoUpload = false,
}) {
  const [file, setFile] = useState(null);
  const [progress, setProgress] = useState(0);
  const [stage, setStage] = useState({ stage: "idle", label: "Ready", progress: 0 });
  const [error, setError] = useState("");
  const [uploading, setUploading] = useState(false);
  const autoUploadKeyRef = useRef("");

  const handleUpload = useCallback(async () => {
    if (!file || uploading) {
      return;
    }

    setUploading(true);
    setError("");

    try {
      console.log("Uploading file from chat:", file.name);
      const result = await uploadDocumentWithProgress({
        file,
        mode: role,
        documentMode: "temporary",
        onProgress: setProgress,
        onStageChange: setStage,
      });

      console.log("Upload completed:", result.document?.backendDocumentId ?? result.document?.documentId ?? "");
      await onUploadComplete?.(result.document);
      setFile(null);
    } catch (requestError) {
      setError(requestError?.message || "Unable to upload this PDF right now.");
    } finally {
      setUploading(false);
    }
  }, [file, onUploadComplete, role, uploading]);

  useEffect(() => {
    if (initialFile) {
      setFile(initialFile);
      setError("");
      autoUploadKeyRef.current = "";
    }
  }, [initialFile]);

  useEffect(() => {
    if (!autoUpload || !file || uploading) {
      return;
    }

    const uploadKey = [file.name, file.size, file.lastModified].join(":");

    if (autoUploadKeyRef.current === uploadKey) {
      return;
    }

    autoUploadKeyRef.current = uploadKey;
    void handleUpload();
  }, [autoUpload, file, handleUpload, uploading]);

  return (
    <div className="compactCenterPage">
      <section className="glassPanel uploadPanelCompact">
        <div className="sectionHeading sectionHeadingCompact">
          <div>
            <h3>{title}</h3>
            <p>{description}</p>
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
