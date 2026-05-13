import { API_BASE_URL, resolveStoredToken } from "./api";

const PROTECTED_DOCUMENT_PATH = /^\/documents\/[^/]+\/file$/i;

function normalizePath(value) {
  return String(value || "").trim().replace(/\\/g, "/");
}

function isAbsoluteUrl(value) {
  return value.startsWith("http://") || value.startsWith("https://");
}

function isProtectedBackendPdfUrl(value) {
  if (!value) {
    return false;
  }

  try {
    const apiBase = new URL(API_BASE_URL);
    const resolved = new URL(value, API_BASE_URL);

    return resolved.origin === apiBase.origin && PROTECTED_DOCUMENT_PATH.test(resolved.pathname);
  } catch {
    return false;
  }
}

export function buildPdfUrl(path) {
  const normalized = normalizePath(path);

  if (!normalized) {
    return "";
  }

  if (isAbsoluteUrl(normalized)) {
    return normalized;
  }

  const cleanPath = normalized.startsWith("/") ? normalized : `/${normalized}`;
  return `${API_BASE_URL}${cleanPath}`;
}

export function buildPdfRequest(path) {
  const url = buildPdfUrl(path);

  if (!url) {
    return "";
  }

  const token = resolveStoredToken();
  if (!token || !isProtectedBackendPdfUrl(url)) {
    return url;
  }

  return {
    url,
    httpHeaders: {
      Authorization: `Bearer ${token}`,
    },
  };
}

export async function openPdfInNewTab(path) {
  const url = buildPdfUrl(path);
  if (!url) {
    return false;
  }

  if (!isProtectedBackendPdfUrl(url)) {
    window.open(url, "_blank", "noopener,noreferrer");
    return true;
  }

  const token = resolveStoredToken();
  if (!token) {
    window.open(url, "_blank", "noopener,noreferrer");
    return true;
  }

  const response = await fetch(url, {
    headers: {
      Authorization: `Bearer ${token}`,
    },
  });

  if (!response.ok) {
    throw new Error(`Failed to open PDF (${response.status})`);
  }

  const blob = await response.blob();
  const blobUrl = window.URL.createObjectURL(blob);
  const opened = window.open(blobUrl, "_blank", "noopener,noreferrer");

  if (!opened) {
    window.location.assign(blobUrl);
  }

  window.setTimeout(() => {
    window.URL.revokeObjectURL(blobUrl);
  }, 60000);

  return true;
}
