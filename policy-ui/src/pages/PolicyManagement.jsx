import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { UploadCloud } from "lucide-react";
import UploadDropzone from "../upload/UploadDropzone";
import { getDocumentModeLabel, uploadDocumentWithProgress } from "../services/documentService";
import IconButton from "../ui/IconButton";

const DELETE_FADE_MS = 180;

function formatDate(value) {
  if (!value) {
    return "Recently added";
  }

  return new Date(value).toLocaleString([], {
    month: "short",
    day: "numeric",
    hour: "numeric",
    minute: "2-digit",
  });
}

function getDocumentActionId(document) {
  return Number.isFinite(document?.backendDocumentId) && document.backendDocumentId > 0
    ? document.backendDocumentId
    : null;
}

export default function PolicyManagement({
  documents = [],
  initialUploadFile = null,
  onUploadComplete,
  onDocumentAction,
  documentActionState = {},
  searchValue = "",
}) {
  const [file, setFile] = useState(null);
  const [progress, setProgress] = useState(0);
  const [stage, setStage] = useState({ label: "Ready" });
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState("");
  const [documentMode, setDocumentMode] = useState("permanent");
  const [actionHint, setActionHint] = useState("");
  const [pendingUpdateDocument, setPendingUpdateDocument] = useState(null);
  const [departingDocumentIds, setDepartingDocumentIds] = useState({});
  const updateInputRef = useRef(null);
  const autoUploadKeyRef = useRef("");
  const safeDocuments = useMemo(() => (Array.isArray(documents) ? documents : []), [documents]);

  const filteredDocuments = useMemo(() => {
    if (!searchValue.trim()) {
      return safeDocuments;
    }

    const query = searchValue.toLowerCase();
    return safeDocuments.filter((document) => {
      const content =
        `${document.name || ""} ${document.scopeLabel || ""} ${getDocumentModeLabel(document)}`
          .toLowerCase();
      return content.includes(query);
    });
  }, [safeDocuments, searchValue]);

  const setDocumentDeparting = useCallback((documentId, departing) => {
    if (documentId === null) {
      return;
    }

    setDepartingDocumentIds((current) => {
      const nextState = { ...current };

      if (departing) {
        nextState[documentId] = true;
      } else {
        delete nextState[documentId];
      }

      return nextState;
    });
  }, []);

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
        mode: "admin",
        documentMode,
        onProgress: setProgress,
        onStageChange: setStage,
      });
      console.log("Upload completed:", result.document?.backendDocumentId ?? result.document?.documentId ?? "");
      await onUploadComplete?.(result.document);
      setFile(null);
      setActionHint("");
    } catch (requestError) {
      setError(requestError?.message || "Unable to upload this PDF right now.");
    } finally {
      setUploading(false);
    }
  }, [documentMode, file, onUploadComplete, uploading]);

  useEffect(() => {
    if (initialUploadFile) {
      setFile(initialUploadFile);
      setError("");
      autoUploadKeyRef.current = "";
    }
  }, [initialUploadFile]);

  useEffect(() => {
    if (!initialUploadFile || !file || uploading) {
      return;
    }

    const uploadKey = [file.name, file.size, file.lastModified].join(":");

    if (autoUploadKeyRef.current === uploadKey) {
      return;
    }

    autoUploadKeyRef.current = uploadKey;
    void handleUpload();
  }, [file, handleUpload, initialUploadFile, uploading]);

  async function handleAction(action, document, options = {}) {
    setActionHint("");
    const actionId = getDocumentActionId(document);
    const isDeleteAction = action === "delete" && actionId !== null;

    if (isDeleteAction) {
      setDocumentDeparting(actionId, true);
      await new Promise((resolve) => window.setTimeout(resolve, DELETE_FADE_MS));
    }

    try {
      const result = await onDocumentAction?.(action, document, options);

      if (result === false && isDeleteAction) {
        setDocumentDeparting(actionId, false);
      }

      if (result !== false) {
        setActionHint(
          action === "delete"
            ? `${document.name} was removed from the library.`
            : action === "reindex"
              ? `${document.name} is reindexing and the status badge will refresh automatically.`
              : `${document.name} is being replaced with the new PDF.`
        );
      }
    } catch (actionError) {
      if (isDeleteAction) {
        setDocumentDeparting(actionId, false);
      }
      console.error(`Document ${action} failed`, actionError);
      setError(actionError?.message || "Unable to complete that document action.");
    } finally {
      if (isDeleteAction) {
        window.setTimeout(() => setDocumentDeparting(actionId, false), 700);
      }
    }
  }

  function openUpdatePicker(document) {
    if (!document?.isActionable) {
      setActionHint(
        document?.temporary
          ? "Temporary session document is not ready for backend actions."
          : "Document not indexed yet."
      );
      return;
    }

    setPendingUpdateDocument(document);
    setActionHint(`Choose a replacement PDF for ${document.name}.`);

    if (updateInputRef.current) {
      updateInputRef.current.value = "";
      updateInputRef.current.click();
    }
  }

  async function handleReplacementSelected(event) {
    const nextFile = event.target.files?.[0];

    if (!nextFile || !pendingUpdateDocument) {
      setPendingUpdateDocument(null);
      return;
    }

    await handleAction("update", pendingUpdateDocument, { file: nextFile });
    setPendingUpdateDocument(null);
  }

  return (
    <div className="splitLayout">
      <section className="glassPanel">
        <div className="sectionHeading">
          <div>
            <h3>Document upload</h3>
            <p>Admins can upload permanent or temporary PDFs without changing the current backend workflow.</p>
          </div>
          <span className="pill">Admin only</span>
        </div>

        <div className="uploadMeta">
          <label className="helperText" htmlFor="admin-document-mode">
            Document type
          </label>
          <select
            id="admin-document-mode"
            className="fieldInput"
            value={documentMode}
            onChange={(event) => setDocumentMode(event.target.value)}
          >
            <option value="permanent">Permanent</option>
            <option value="temporary">Temporary</option>
          </select>
        </div>

        <UploadDropzone file={file} onFileSelect={setFile} compact />
        <input
          ref={updateInputRef}
          type="file"
          accept="application/pdf,.pdf"
          style={{ display: "none" }}
          onChange={handleReplacementSelected}
        />

        <div className="uploadMeta">
          <div className="progressBar">
            <span style={{ width: `${progress}%` }} />
          </div>
          <div className="helperText">{stage.label}</div>
        </div>

        {error ? <div className="errorBanner">{error}</div> : null}
        {actionHint ? <div className="helperText">{actionHint}</div> : null}

        <button type="button" className="primaryButton" onClick={handleUpload} disabled={!file || uploading}>
          <UploadCloud size={16} />
          {uploading ? stage.label : "Upload PDF"}
        </button>
      </section>

      <section className="glassPanel">
        <div className="sectionHeading">
          <div>
            <h3>Document library</h3>
            <p>Admins can view both permanent and temporary documents, plus admin-only controls.</p>
          </div>
        </div>

        <div className="listPanel">
          {Array.isArray(filteredDocuments) && filteredDocuments.length ? (
            filteredDocuments.map((document) => {
                const actionId = getDocumentActionId(document);
                const actionBusy = actionId !== null ? Boolean(documentActionState[actionId]) : false;
                const isDeparting = actionId !== null ? Boolean(departingDocumentIds[actionId]) : false;
                const actionDisabledReason = document.isActionable
                  ? ""
                  : document.temporary
                    ? "Temporary session document"
                    : "Document not indexed yet";

                return (
                  <div
                    key={document.id ?? `${document.name}-${document.addedAt}`}
                    style={{
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "space-between",
                      gap: 16,
                      padding: 16,
                      borderRadius: 16,
                      border: "1px solid var(--border)",
                      background: "rgba(148, 163, 184, 0.05)",
                      opacity: isDeparting ? 0 : 1,
                      transform: isDeparting ? "translateX(18px) scale(0.985)" : "translateX(0) scale(1)",
                      pointerEvents: isDeparting ? "none" : "auto",
                      transition: "opacity 0.18s ease, transform 0.18s ease",
                    }}
                    >
                    <div style={{ minWidth: 0, flex: 1, display: "grid", gap: 8 }}>
                      <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
                        <strong style={{ minWidth: 0, overflow: "hidden", textOverflow: "ellipsis" }}>
                          {document.name}
                        </strong>
                        <span className="pill">{getDocumentModeLabel(document)}</span>
                        <span
                          className={`statusBadge ${
                            document.status === "embedded"
                              ? "statusBadgeEmbedded"
                              : document.status === "failed"
                                ? "statusBadgeFailed"
                                : "statusBadgeProcessing"
                          }`}
                        >
                          {document.status || "processing"}
                        </span>
                      </div>
                      <p style={{ margin: 0 }}>{document.scopeLabel || "Document"}</p>
                      <p style={{ margin: 0, color: "var(--text-muted)" }}>
                        Updated {formatDate(document.lastReferencedAt || document.addedAt)}
                      </p>
                      {!document.isActionable ? (
                        <p style={{ margin: 0, color: "var(--text-muted)", fontSize: 12 }}>
                          {actionDisabledReason}
                        </p>
                      ) : null}
                    </div>

                    <div
                      style={{
                        display: "flex",
                        flexDirection: "column",
                        alignItems: "center",
                        gap: 6,
                        width: 48,
                        flexShrink: 0,
                      }}
                    >
                      <IconButton
                        icon={actionBusy && documentActionState[actionId] === "update" ? "spinner" : "edit"}
                        iconClassName={actionBusy && documentActionState[actionId] === "update" ? "spin" : ""}
                        label="Replace document"
                        title={actionDisabledReason || "Replace document"}
                        iconOnly
                        quiet
                        compact
                        disabled={!document.isActionable || actionBusy || isDeparting}
                        onClick={() => openUpdatePicker(document)}
                      />
                      <IconButton
                        icon={actionBusy && documentActionState[actionId] === "reindex" ? "spinner" : "refresh"}
                        iconClassName={actionBusy && documentActionState[actionId] === "reindex" ? "spin" : ""}
                        label="Reindex document"
                        title={actionDisabledReason || "Reindex document"}
                        iconOnly
                        quiet
                        compact
                        disabled={!document.isActionable || actionBusy || isDeparting}
                        onClick={() => handleAction("reindex", document)}
                      />
                      <IconButton
                        icon={isDeparting || (actionBusy && documentActionState[actionId] === "delete") ? "spinner" : "delete"}
                        iconClassName={isDeparting || (actionBusy && documentActionState[actionId] === "delete") ? "spin" : ""}
                        label="Delete document"
                        title={isDeparting ? "Deleting document..." : actionDisabledReason || "Delete document"}
                        iconOnly
                        quiet
                        compact
                        disabled={!document.isActionable || actionBusy || isDeparting}
                        onClick={() => handleAction("delete", document)}
                      />
                    </div>
                  </div>
                );
              })
          ) : (
            <div className="emptyStateCard">
              <strong>No documents yet</strong>
              <span>Upload a permanent or temporary PDF to populate the admin library.</span>
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
