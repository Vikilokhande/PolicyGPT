import { useMemo, useState } from "react";
import { UploadCloud } from "lucide-react";
import UploadDropzone from "../upload/UploadDropzone";
import { uploadDocumentWithProgress } from "../services/documentService";

export default function PolicyManagement({ policies, onUploadComplete, searchValue }) {
  const [file, setFile] = useState(null);
  const [progress, setProgress] = useState(0);
  const [stage, setStage] = useState({ label: "Ready" });
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState("");

  const filteredPolicies = useMemo(() => {
    if (!searchValue.trim()) {
      return policies;
    }

    const query = searchValue.toLowerCase();
    return policies.filter((policy) => policy.name.toLowerCase().includes(query));
  }, [policies, searchValue]);

  async function handleUpload() {
    if (!file || uploading) {
      return;
    }

    setUploading(true);
    setError("");

    try {
      const result = await uploadDocumentWithProgress({
        file,
        mode: "admin",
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
    <div className="splitLayout">
      <section className="glassPanel">
        <div className="sectionHeading">
          <div>
            <h3>Policies</h3>
            <p>Upload policy PDFs without changing the current backend workflow.</p>
          </div>
        </div>

        <UploadDropzone file={file} onFileSelect={setFile} compact />

        <div className="uploadMeta">
          <div className="progressBar">
            <span style={{ width: `${progress}%` }} />
          </div>
          <div className="helperText">{stage.label}</div>
        </div>

        {error ? <div className="errorBanner">{error}</div> : null}

        <button type="button" className="primaryButton" onClick={handleUpload} disabled={!file || uploading}>
          <UploadCloud size={16} />
          {uploading ? stage.label : "Upload policy"}
        </button>
      </section>

      <section className="glassPanel">
        <div className="sectionHeading">
          <div>
            <h3>Policy library</h3>
            <p>Current policies visible in the admin workspace.</p>
          </div>
        </div>

        <div className="listPanel">
          {filteredPolicies.length ? (
            filteredPolicies.map((policy) => (
              <div key={policy.id} className="requestRow">
                <div>
                  <strong>{policy.name}</strong>
                  <p>{policy.scopeLabel || "Company policy"}</p>
                </div>
                <div className="requestMeta">
                  <span className="pill">Active</span>
                  <span className="pill">Indexed</span>
                </div>
              </div>
            ))
          ) : (
            <div className="emptyStateCard">
              <strong>No policies yet</strong>
              <span>Upload a policy PDF to populate the admin library.</span>
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
