import { useCallback, useEffect, useState } from "react";
import { Building2, RefreshCw, Trash2, Upload } from "lucide-react";
import API, { getAuthHeaders } from "../services/api";
import { normalizeDocumentRecord } from "../services/documentService";
import { getPolicyErrorMessage } from "../services/policyService";

const DELETE_FADE_MS = 180;

function StatusBadge({ status }) {
  const colour =
    status === "embedded"
      ? "#22d3ee"
      : status === "failed"
      ? "#f87171"
      : "#a78bfa";

  return (
    <span
      style={{
        fontSize: 11,
        fontWeight: 700,
        letterSpacing: "0.06em",
        padding: "2px 8px",
        borderRadius: 999,
        background: `${colour}22`,
        color: colour,
        border: `1px solid ${colour}44`,
        textTransform: "uppercase",
      }}
    >
      {status}
    </span>
  );
}

export default function CompanyDocumentsPage({ token, onDocumentAction, documentActionState }) {
  const [documents, setDocuments] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [uploadFile, setUploadFile] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState("");
  const [departingDocumentIds, setDepartingDocumentIds] = useState({});

  const fetchDocuments = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const response = await API.get("/documents/company", {
        headers: getAuthHeaders(token),
      });
      setDocuments(
        (response.data?.documents || []).map(normalizeDocumentRecord).filter(Boolean)
      );
    } catch (err) {
      setError(getPolicyErrorMessage(err, "Unable to load company documents."));
    } finally {
      setLoading(false);
    }
  }, [token]);

  useEffect(() => {
    fetchDocuments();
  }, [fetchDocuments]);

  async function handleUpload(e) {
    e.preventDefault();
    if (!uploadFile) return;
    setUploading(true);
    setUploadError("");
    try {
      const formData = new FormData();
      formData.append("file", uploadFile);
      formData.append("document_mode", "permanent");
      formData.append("visibility", "company");
      await API.post("/upload", formData, {
        headers: {
          "Content-Type": "multipart/form-data",
          ...getAuthHeaders(token),
        },
        timeout: 120000,
      });
      setUploadFile(null);
      await fetchDocuments();
    } catch (err) {
      setUploadError(getPolicyErrorMessage(err, "Upload failed. Make sure you are uploading a PDF."));
    } finally {
      setUploading(false);
    }
  }

  async function handleDelete(document) {
    if (!window.confirm(`Delete "${document.name}"? This cannot be undone.`)) return;
    const actionId = document?.backendDocumentId ?? document?.id;

    setDepartingDocumentIds((current) => ({
      ...current,
      [actionId]: true,
    }));
    await new Promise((resolve) => window.setTimeout(resolve, DELETE_FADE_MS));

    try {
      await onDocumentAction?.("delete", document);
      setDocuments((current) =>
        current.filter((item) => item.backendDocumentId !== actionId && item.id !== actionId)
      );
      await fetchDocuments();
    } catch {
      setDepartingDocumentIds((current) => {
        const nextState = { ...current };
        delete nextState[actionId];
        return nextState;
      });
    }
  }

  async function handleReindex(document) {
    try {
      await onDocumentAction?.("reindex", document);
      await fetchDocuments();
    } catch {
      // ignore
    }
  }

  return (
    <div
      style={{
        maxWidth: 860,
        margin: "0 auto",
        padding: "32px 24px",
        display: "flex",
        flexDirection: "column",
        gap: 28,
      }}
    >
      {/* Header */}
      <div style={{ display: "flex", alignItems: "center", gap: 14 }}>
        <div
          style={{
            width: 40,
            height: 40,
            borderRadius: 12,
            background: "linear-gradient(135deg, #4f8cff 0%, #38bdf8 100%)",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            flexShrink: 0,
          }}
        >
          <Building2 size={20} color="#fff" />
        </div>
        <div>
          <h1
            style={{
              margin: 0,
              fontSize: 22,
              fontWeight: 700,
              color: "var(--text-primary)",
            }}
          >
            Company Documents
          </h1>
          <p style={{ margin: 0, fontSize: 13, color: "var(--text-secondary)" }}>
            Shared knowledge base — visible to all employees and HR
          </p>
        </div>
      </div>

      {/* Upload area */}
      <form
        onSubmit={handleUpload}
        style={{
          background: "rgba(79,140,255,0.06)",
          border: "1.5px dashed rgba(79,140,255,0.28)",
          borderRadius: 14,
          padding: "20px 24px",
          display: "flex",
          alignItems: "center",
          gap: 16,
          flexWrap: "wrap",
        }}
      >
        <Upload size={18} color="#4f8cff" style={{ flexShrink: 0 }} />
        <input
          id="company-doc-upload-input"
          type="file"
          accept="application/pdf"
          style={{
            flex: 1,
            minWidth: 200,
            color: "var(--text-secondary)",
            fontSize: 13,
            background: "transparent",
            border: "none",
            outline: "none",
          }}
          onChange={(e) => {
            setUploadFile(e.target.files?.[0] || null);
            setUploadError("");
          }}
        />
        <button
          id="company-doc-upload-btn"
          type="submit"
          disabled={!uploadFile || uploading}
          style={{
            padding: "8px 20px",
            borderRadius: 999,
            border: "none",
            background: "linear-gradient(135deg, #4f8cff 0%, #38bdf8 100%)",
            color: "#fff",
            fontWeight: 700,
            fontSize: 13,
            cursor: uploadFile && !uploading ? "pointer" : "not-allowed",
            opacity: uploadFile && !uploading ? 1 : 0.55,
            flexShrink: 0,
          }}
        >
          {uploading ? "Uploading…" : "Upload as Company Doc"}
        </button>
        {uploadError && (
          <p style={{ width: "100%", margin: 0, color: "#f87171", fontSize: 13 }}>
            {uploadError}
          </p>
        )}
      </form>

      {/* Doc list */}
      {loading ? (
        <div style={{ color: "var(--text-muted)", fontSize: 14, textAlign: "center", padding: 40 }}>
          Loading company documents…
        </div>
      ) : error ? (
        <div style={{ color: "#f87171", fontSize: 14, padding: 20 }}>{error}</div>
      ) : documents.length === 0 ? (
        <div
          style={{
            textAlign: "center",
            padding: "48px 24px",
            color: "var(--text-muted)",
            fontSize: 14,
          }}
        >
          No company documents yet. Upload a PDF above to get started.
        </div>
      ) : (
        <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          {documents.map((doc) => {
            const actionId = doc.backendDocumentId;
            const actionState = actionId !== null && actionId !== undefined ? documentActionState?.[actionId] : "";
            const isDeparting = Boolean(departingDocumentIds[actionId]);
            const isActioning = Boolean(actionState) || isDeparting;

            return (
              <div
                key={doc.id}
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: 14,
                  padding: "14px 18px",
                  borderRadius: 12,
                  background: "rgba(255,255,255,0.03)",
                  border: "1px solid rgba(148,163,184,0.11)",
                  opacity: isDeparting ? 0 : 1,
                  transform: isDeparting ? "translateX(18px) scale(0.985)" : "translateX(0) scale(1)",
                  pointerEvents: isDeparting ? "none" : "auto",
                  transition: "background 0.18s, opacity 0.18s ease, transform 0.18s ease",
                }}
              >
                <Building2 size={16} color="#4f8cff" style={{ flexShrink: 0 }} />
                <div style={{ flex: 1, minWidth: 0 }}>
                  <div
                    style={{
                      fontSize: 14,
                      fontWeight: 600,
                      color: "var(--text-primary)",
                      overflow: "hidden",
                      textOverflow: "ellipsis",
                      whiteSpace: "nowrap",
                    }}
                  >
                    {doc.name}
                  </div>
                  <div style={{ fontSize: 12, color: "var(--text-muted)", marginTop: 2 }}>
                    {doc.chunkCount > 0 ? `${doc.chunkCount} chunks` : "Processing…"} ·{" "}
                    {doc.addedAt ? new Date(doc.addedAt).toLocaleDateString() : ""}
                  </div>
                </div>
                <StatusBadge status={doc.status} />
                <button
                  id={`reindex-doc-${doc.backendDocumentId}`}
                  type="button"
                  title="Reindex"
                  disabled={isActioning}
                  onClick={() => handleReindex(doc)}
                  style={{
                    background: "none",
                    border: "none",
                    cursor: isActioning ? "not-allowed" : "pointer",
                    color: "var(--text-secondary)",
                    padding: 6,
                    borderRadius: 8,
                    opacity: isActioning ? 0.4 : 1,
                  }}
                >
                  <RefreshCw size={15} />
                </button>
                <button
                  id={`delete-doc-${doc.backendDocumentId}`}
                  type="button"
                  title="Delete"
                  disabled={isActioning}
                  onClick={() => handleDelete(doc)}
                  style={{
                    background: "none",
                    border: "none",
                    cursor: isActioning ? "not-allowed" : "pointer",
                    color: "#f87171",
                    padding: 6,
                    borderRadius: 8,
                    opacity: isActioning ? 0.4 : 1,
                  }}
                >
                  <Trash2 size={15} />
                </button>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
