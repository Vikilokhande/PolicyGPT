import API, { getAuthHeaders } from "./api";
import { getPolicyErrorMessage } from "./policyService";

function wait(ms) {
  return new Promise((resolve) => window.setTimeout(resolve, ms));
}

async function withRetry(task, retries = 2) {
  let lastError;

  for (let attempt = 0; attempt <= retries; attempt += 1) {
    try {
      return await task(attempt);
    } catch (error) {
      lastError = error;

      if (attempt >= retries) {
        break;
      }

      await wait((attempt + 1) * 900);
    }
  }

  throw lastError;
}

export function normalizeEmbeddingStatus(status) {
  const normalizedStatus = String(status || "").toLowerCase();

  if (["completed", "embedded", "ready"].includes(normalizedStatus)) {
    return "embedded";
  }

  if (normalizedStatus === "failed") {
    return "failed";
  }

  return "processing";
}

export function normalizeDocumentMode(mode, fallbackRole = "employee") {
  const normalizedMode = String(mode || "").toLowerCase().trim();

  if (["temporary", "user_upload", "upload"].includes(normalizedMode)) {
    return "temporary";
  }

  if (["permanent", "policy"].includes(normalizedMode)) {
    return "permanent";
  }

  return fallbackRole === "admin" ? "permanent" : "temporary";
}

export function getDocumentModePresentation(mode, fallbackRole = "employee") {
  const documentMode = normalizeDocumentMode(mode, fallbackRole);

  if (documentMode === "temporary") {
    return {
      documentMode,
      origin: "upload",
      temporary: true,
      scopeLabel: fallbackRole === "employee" ? "My uploaded document" : "Temporary document",
    };
  }

  return {
    documentMode,
    origin: "policy",
    temporary: false,
    scopeLabel: "Company policy",
  };
}

export function getDocumentModeLabel(document) {
  return normalizeDocumentMode(
    document?.documentMode || document?.document_type || (document?.temporary ? "temporary" : "permanent")
  ) === "temporary"
    ? "Temporary"
    : "Permanent";
}

export function normalizeBackendDocumentId(value) {
  const normalized = Number(value);

  if (!Number.isFinite(normalized) || Number.isNaN(normalized) || normalized <= 0) {
    return null;
  }

  return normalized;
}

export function createUploadRecord(file, response, mode = "employee", documentMode) {
  const now = new Date().toISOString();
  const displayName = response?.filename || file?.name || "document.pdf";
  const storedFileName = response?.stored_filename || displayName;
  const backendDocumentId = normalizeBackendDocumentId(
    response?.document_id ?? response?.id ?? response?.backendDocumentId
  );
  const presentation = getDocumentModePresentation(
    response?.document_mode || response?.document_type || documentMode,
    mode
  );

  return {
    id: backendDocumentId,
    backendDocumentId,
    documentId: backendDocumentId ? String(backendDocumentId) : "",
    name: displayName,
    storedFilename: storedFileName,
    origin: presentation.origin,
    status: normalizeEmbeddingStatus(response?.embedding_status),
    temporary: presentation.temporary,
    documentMode: presentation.documentMode,
    uiDocumentModeLocked: true,
    scopeLabel: presentation.scopeLabel,
    addedAt: now,
    lastReferencedAt: now,
    chunkCount: response?.chunk_count || 0,
    sourceLink: response?.source_link || "",
    fileSize: response?.file_size || file?.size || 0,
    isActionable: backendDocumentId !== null,
  };
}

export function normalizeDocumentRecord(document) {
  if (!document) {
    return null;
  }

  const presentation = getDocumentModePresentation(document.document_mode || document.document_type);
  const backendDocumentId = normalizeBackendDocumentId(
    document.document_id ?? document.id ?? document.backendDocumentId
  );

  return {
    id: backendDocumentId,
    backendDocumentId,
    documentId: backendDocumentId ? String(backendDocumentId) : "",
    name: document.filename || document.stored_filename || "Document",
    storedFilename: document.stored_filename || document.filename || "",
    origin: presentation.origin,
    status: normalizeEmbeddingStatus(document.embedding_status),
    temporary: presentation.temporary,
    documentMode: presentation.documentMode,
    scopeLabel: presentation.scopeLabel,
    // Propagate backend source_type / visibility for scope-based filtering
    source_type: document.source_type || document.visibility || (presentation.temporary ? "personal" : "company"),
    addedAt: document.upload_date || new Date().toISOString(),
    lastReferencedAt: document.upload_date || new Date().toISOString(),
    chunkCount: document.chunk_count || 0,
    sourceLink: document.source_link || "",
    fileSize: document.file_size || 0,
    vectorCollection: document.vector_collection || "",
    embeddingModel: document.embedding_model || "",
    isActionable: backendDocumentId !== null,
  };
}

export async function getDocuments(token) {
  const response = await API.get("/documents", {
    headers: getAuthHeaders(token),
  });
  return (response.data?.documents || [])
    .map(normalizeDocumentRecord)
    .filter(Boolean);
}

function requireBackendDocumentId(documentId) {
  const normalizedDocumentId = normalizeBackendDocumentId(documentId);

  if (normalizedDocumentId === null || normalizedDocumentId <= 0) {
    throw new Error("Invalid document ID.");
  }

  return normalizedDocumentId;
}

export async function deleteDocumentRecord(documentId, token) {
  const normalizedDocumentId = requireBackendDocumentId(documentId);
  const response = await API.post("/documents/delete", {
    document_id: normalizedDocumentId,
    id: normalizedDocumentId,
  }, {
    headers: getAuthHeaders(token),
  });

  return {
    ...response.data,
    document: normalizeDocumentRecord(response.data?.document),
  };
}

export async function reindexDocumentRecord(documentId, token) {
  const normalizedDocumentId = requireBackendDocumentId(documentId);
  const response = await API.post("/documents/reindex", {
    document_id: normalizedDocumentId,
    id: normalizedDocumentId,
  }, {
    headers: getAuthHeaders(token),
  });

  return {
    ...response.data,
    document: normalizeDocumentRecord(response.data?.document),
  };
}

export async function updateDocumentRecordFile(documentId, file, token) {
  const normalizedDocumentId = requireBackendDocumentId(documentId);
  const formData = new FormData();
  formData.append("document_id", String(normalizedDocumentId));
  formData.append("file", file);

  const response = await API.post("/documents/update", formData, {
    headers: {
      "Content-Type": "multipart/form-data",
      ...getAuthHeaders(token),
    },
  });

  return {
    ...response.data,
    document: normalizeDocumentRecord(response.data?.document),
  };
}

export async function uploadDocumentWithProgress({
  file,
  mode = "employee",
  documentMode,
  visibility = "private",  // "private" (personal) | "company" (admin only)
  onProgress,
  onStageChange,
  retries = 1,
  timeoutMs = 120000,
}) {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("document_mode", normalizeDocumentMode(documentMode, mode));
  formData.append("visibility", visibility === "company" ? "company" : "private");
  let stageTimers = [];

  const setStage = (stage, progress) => {
    onStageChange?.({
      stage,
      progress,
      label:
        stage === "uploading"
          ? "Uploading"
          : stage === "extracting"
            ? "Extracting text"
            : stage === "embedding"
              ? "Generating embeddings"
              : stage === "ready"
                ? "Ready"
                : "Timed out",
    });
  };

  const clearTimers = () => {
    stageTimers.forEach((timer) => window.clearTimeout(timer));
    stageTimers = [];
  };

  setStage("uploading", 0);

  try {
    const response = await withRetry(
      () =>
        API.post("/upload", formData, {
          timeout: timeoutMs,
          headers: {
            "Content-Type": "multipart/form-data",
          },
          onUploadProgress: (event) => {
            if (!event.total) {
              return;
            }

            const progress = Math.min(100, Math.round((event.loaded / event.total) * 100));
            onProgress?.(progress);

            if (progress >= 100 && stageTimers.length === 0) {
              setStage("extracting", 100);
              stageTimers = [
                window.setTimeout(() => setStage("embedding", 100), 1400),
              ];
            }
          },
        }),
      retries
    );

    clearTimers();
    setStage("ready", 100);
    onProgress?.(100);

    return {
      response: response.data,
      document: createUploadRecord(file, response.data, mode, documentMode),
    };
  } catch (error) {
    clearTimers();

    if (error.code === "ECONNABORTED") {
      setStage("timeout", 100);
      throw new Error("Upload timed out. Please retry in a moment.");
    }

    throw new Error(getPolicyErrorMessage(error, "Unable to upload this PDF right now."));
  }
}
