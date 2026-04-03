import API from "./api";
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

export function createUploadRecord(file, response, mode = "employee") {
  const now = new Date().toISOString();
  const displayName = response?.filename || file?.name || "document.pdf";
  const storedFileName = response?.stored_filename || displayName;

  return {
    id: `upload:${storedFileName.toLowerCase()}`,
    documentId: response?.document_id || storedFileName,
    name: displayName,
    storedFilename: storedFileName,
    origin: mode === "admin" ? "policy" : "upload",
    status: normalizeEmbeddingStatus(response?.embedding_status),
    temporary: mode === "employee",
    scopeLabel: mode === "employee" ? "My uploaded document" : "Company policy",
    addedAt: now,
    lastReferencedAt: now,
    chunkCount: response?.chunk_count || 0,
    sourceLink: response?.source_link || "",
    fileSize: response?.file_size || file?.size || 0,
  };
}

export function normalizeDocumentRecord(document) {
  if (!document) {
    return null;
  }

  return {
    id: `upload:${String(document.document_id || document.stored_filename || document.filename || "document").toLowerCase()}`,
    documentId: document.document_id || "",
    name: document.filename || document.stored_filename || "Document",
    storedFilename: document.stored_filename || document.filename || "",
    origin: document.document_type === "policy" ? "policy" : "upload",
    status: normalizeEmbeddingStatus(document.embedding_status),
    temporary: document.document_type !== "policy",
    scopeLabel: document.document_type === "policy" ? "Company policy" : "My uploaded document",
    addedAt: document.upload_date || new Date().toISOString(),
    lastReferencedAt: document.upload_date || new Date().toISOString(),
    chunkCount: document.chunk_count || 0,
    sourceLink: document.source_link || "",
    fileSize: document.file_size || 0,
    vectorCollection: document.vector_collection || "",
    embeddingModel: document.embedding_model || "",
  };
}

export async function getDocuments() {
  const response = await API.get("/documents");
  return (response.data?.documents || [])
    .map(normalizeDocumentRecord)
    .filter(Boolean);
}

export async function uploadDocumentWithProgress({
  file,
  mode = "employee",
  onProgress,
  onStageChange,
  retries = 1,
  timeoutMs = 120000,
}) {
  const formData = new FormData();
  formData.append("file", file);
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
      document: createUploadRecord(file, response.data, mode),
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
