import { useState } from "react";
import { summarizeDocument } from "../services/policyService";

export default function DocumentSummary() {
  const [file, setFile] = useState(null);
  const [summary, setSummary] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const handleSubmit = async (event) => {
    event.preventDefault();

    if (!file) {
      setError("Select a PDF file first.");
      return;
    }

    setLoading(true);
    setError("");
    setSummary("");

    try {
      const response = await summarizeDocument(file);
      setSummary(response.summary || "");
    } catch (requestError) {
      setError(requestError.response?.data?.detail || requestError.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <section className="sidePanel">
      <div className="panelHeader">
        <div>
          <h2>Document Summary</h2>
          <p>Upload a temporary PDF and get a quick summary without indexing it.</p>
        </div>
      </div>

      <form className="uploadForm" onSubmit={handleSubmit}>
        <label className="uploadDropzone">
          <span>{file ? file.name : "Choose a PDF file"}</span>
          <input
            type="file"
            accept="application/pdf"
            onChange={(event) => setFile(event.target.files?.[0] || null)}
          />
        </label>

        <button type="submit" className="primaryButton" disabled={loading}>
          {loading ? "Summarizing..." : "Summarize Document"}
        </button>
      </form>

      {summary ? <div className="summaryText">{summary}</div> : null}
      {error ? <p className="panelError">{error}</p> : null}
    </section>
  );
}
