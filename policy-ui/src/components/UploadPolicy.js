import { useState } from "react";
import { uploadPolicyFile } from "../services/policyService";

export default function UploadPolicy({ onUploadSuccess }) {
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");

  const handleUpload = async (event) => {
    event.preventDefault();

    if (!file) {
      setError("Select a PDF policy file first.");
      return;
    }

    setLoading(true);
    setError("");
    setMessage("");

    try {
      const response = await uploadPolicyFile(file);
      setMessage(`${response.filename} uploaded and indexed successfully.`);
      setFile(null);
      onUploadSuccess?.(response);
    } catch (uploadError) {
      setError(uploadError.response?.data?.detail || uploadError.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <section className="sidePanel">
      <div className="panelHeader">
        <div>
          <h2>Upload Policy</h2>
          <p>Upload a PDF and index it through the existing document pipeline.</p>
        </div>
      </div>

      <form className="uploadForm" onSubmit={handleUpload}>
        <label className="uploadDropzone">
          <span>{file ? file.name : "Choose a PDF file"}</span>
          <input
            type="file"
            accept="application/pdf"
            onChange={(event) => setFile(event.target.files?.[0] || null)}
          />
        </label>

        <button type="submit" className="primaryButton" disabled={loading}>
          {loading ? "Uploading..." : "Upload Policy"}
        </button>
      </form>

      {message ? <p className="panelSuccess">{message}</p> : null}
      {error ? <p className="panelError">{error}</p> : null}
    </section>
  );
}
