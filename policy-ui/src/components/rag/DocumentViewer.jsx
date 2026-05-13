import { X, FileText, ChevronLeft, ChevronRight, AlertTriangle } from "lucide-react";
import { Document, Page, pdfjs } from "react-pdf";
import { useEffect, useState, useMemo, useRef } from "react";
import "react-pdf/dist/esm/Page/AnnotationLayer.css";
import "react-pdf/dist/esm/Page/TextLayer.css";
import { buildPdfRequest, buildPdfUrl, openPdfInNewTab } from "../../services/pdfAccess";

// Use CDN worker URL matching the installed pdfjs-dist version (4.8.69).
// react-pdf v9+ bundles pdfjs-dist v4.x which ships .mjs workers.
pdfjs.GlobalWorkerOptions.workerSrc = `https://cdnjs.cloudflare.com/ajax/libs/pdf.js/${pdfjs.version}/pdf.worker.min.mjs`;

/**
 * Resolve a valid absolute PDF URL from the activeDocument object.
 * Handles snake_case / camelCase variants, relative paths, and falls
 * back to the `/documents/{id}/file` serving endpoint when no explicit
 * URL is present.
 */
function resolvePdfUrl(activeDocument) {
  if (!activeDocument) return "";

  const raw =
    activeDocument.url ||
    activeDocument.file_url ||
    activeDocument.fileUrl ||
    activeDocument.source_link ||
    activeDocument.sourceLink ||
    activeDocument.highlighted_pdf_path ||
    activeDocument.highlightedPdfPath ||
    "";

  if (raw) {
    // Normalize backslashes (Windows paths from backend)
    const url = raw.replace(/\\/g, "/");

    if (url.startsWith("http://") || url.startsWith("https://")) {
      return url;
    }

    return url;
  }

  // Fallback: use the document file serving endpoint
  const docId =
    activeDocument.backendDocumentId ||
    activeDocument.documentId ||
    activeDocument.document_id ||
    activeDocument.id ||
    "";
  if (docId) {
    return `/documents/${docId}/file`;
  }

  return "";
}

/**
 * Build an array of highlight keywords from the answer text.
 * Splits on sentence boundaries first, then falls back to significant words
 * (length >= 4) to avoid over-highlighting common short words.
 */
function buildHighlightKeywords(answerText) {
  if (!answerText || typeof answerText !== "string") return [];

  const trimmed = answerText.trim();
  if (!trimmed) return [];

  // Use the full answer if short enough (≤60 chars) — likely a direct phrase match
  if (trimmed.length <= 60) {
    return [trimmed.toLowerCase()];
  }

  // Split into significant words (4+ chars), deduplicate, take top 12
  const stopWords = new Set([
    "this", "that", "with", "from", "have", "will", "been", "were", "they",
    "their", "them", "than", "also", "into", "each", "which", "when", "what",
    "your", "about", "would", "could", "should", "does", "more", "some",
    "only", "other", "such", "very", "just", "then",
  ]);

  const words = trimmed
    .split(/\s+/)
    .map((w) => w.replace(/[^\w]/g, "").toLowerCase())
    .filter((w) => w.length >= 4 && !stopWords.has(w));

  const unique = [...new Set(words)];
  return unique.slice(0, 12);
}

/**
 * customTextRenderer that wraps matching keywords in <mark> tags.
 */
function makeTextRenderer(keywords) {
  if (!keywords || keywords.length === 0) return undefined;

  return ({ str }) => {
    const lower = str.toLowerCase();
    let hasMatch = false;

    for (const kw of keywords) {
      if (lower.includes(kw)) {
        hasMatch = true;
        break;
      }
    }

    if (!hasMatch) return str;

    // Wrap the entire text span in a mark when any keyword matches
    return `<mark style="background:#facc15;color:#1a1a2e;border-radius:2px;padding:0 1px">${str}</mark>`;
  };
}

export default function DocumentViewer({ activeDocument, onClose }) {
  const docPage = activeDocument?.page || activeDocument?.pageNumber || 1;
  const answerText = activeDocument?.text || activeDocument?.answerText || "";

  const [numPages, setNumPages] = useState(null);
  const [currentPage, setCurrentPage] = useState(docPage);
  const [loadError, setLoadError] = useState(false);

  const resolvedPdfUrl = resolvePdfUrl(activeDocument);
  const pdfFile = useMemo(() => buildPdfRequest(resolvedPdfUrl), [resolvedPdfUrl]);
  const directOpenUrl = useMemo(() => buildPdfUrl(resolvedPdfUrl), [resolvedPdfUrl]);
  const highlightKeywords = buildHighlightKeywords(answerText);
  const customTextRenderer = makeTextRenderer(highlightKeywords);
  const contentRef = useRef(null);

  // Reset state when the source document changes
  useEffect(() => {
    setCurrentPage(docPage);
    setNumPages(null);
    setLoadError(false);
  }, [activeDocument, docPage, resolvedPdfUrl]);

  // Auto-scroll to first highlighted <mark> after the page renders
  useEffect(() => {
    if (!highlightKeywords.length) return;

    // Wait for react-pdf to finish rendering the text layer
    const timer = setTimeout(() => {
      const container = contentRef.current;
      if (!container) return;

      const mark = container.querySelector("mark");
      if (mark) {
        mark.scrollIntoView({ behavior: "smooth", block: "center" });
      }
    }, 600);

    return () => clearTimeout(timer);
  }, [currentPage, numPages, highlightKeywords.length, resolvedPdfUrl]);

  const handleOpenDirectly = async (event) => {
    event.preventDefault();
    if (!resolvedPdfUrl) {
      return;
    }

    try {
      await openPdfInNewTab(resolvedPdfUrl);
    } catch (error) {
      console.error("[DocumentViewer] Failed to open PDF directly:", resolvedPdfUrl, error);
    }
  };

  if (!activeDocument) return null;

  const handleLoadSuccess = ({ numPages: nextNumPages }) => {
    setNumPages(nextNumPages);
    setLoadError(false);
  };

  const handleLoadError = (error) => {
    console.error("[DocumentViewer] Failed to load PDF:", resolvedPdfUrl, error);
    setLoadError(true);
  };

  return (
    <div
      style={{
        width: 420,
        maxWidth: "40vw",
        borderLeft: "1px solid rgba(255,255,255,0.06)",
        background: "#1a1a2e",
        display: "flex",
        flexDirection: "column",
        height: "100%",
        overflow: "hidden",
        flexShrink: 0,
      }}
    >
      {/* Header */}
      <div
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          padding: "10px 14px",
          borderBottom: "1px solid rgba(255,255,255,0.06)",
          flexShrink: 0,
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 8, minWidth: 0, flex: 1 }}>
          <FileText size={14} style={{ color: "#8e8ea0", flexShrink: 0 }} />
          <span
            style={{
              fontSize: 13,
              fontWeight: 500,
              color: "#ececf1",
              overflow: "hidden",
              textOverflow: "ellipsis",
              whiteSpace: "nowrap",
            }}
          >
            {activeDocument.label || activeDocument.name || activeDocument.title || "Document"}
          </span>
          <span style={{ fontSize: 11, color: "#6b6b7b", flexShrink: 0 }}>
            {activeDocument.origin === "upload" ? "Personal" : "Company"}
          </span>
        </div>
        <button
          onClick={onClose}
          style={{
            width: 28,
            height: 28,
            borderRadius: 6,
            border: "none",
            background: "transparent",
            color: "#8e8ea0",
            display: "grid",
            placeItems: "center",
            cursor: "pointer",
            flexShrink: 0,
          }}
          onMouseEnter={(e) => {
            e.currentTarget.style.background = "rgba(255,255,255,0.06)";
            e.currentTarget.style.color = "#ececf1";
          }}
          onMouseLeave={(e) => {
            e.currentTarget.style.background = "transparent";
            e.currentTarget.style.color = "#8e8ea0";
          }}
        >
          <X size={15} />
        </button>
      </div>

      {/* PDF content area */}
      <div ref={contentRef} style={{ flex: 1, overflowY: "auto", background: "#f5f5f5" }}>
        {loadError ? (
          /* Error fallback */
          <div
            style={{
              display: "flex",
              flexDirection: "column",
              alignItems: "center",
              justifyContent: "center",
              height: "100%",
              gap: 10,
              color: "#6b6b7b",
              padding: 32,
              textAlign: "center",
            }}
          >
            <AlertTriangle size={36} style={{ color: "#ef4444", opacity: 0.6 }} />
            <p style={{ margin: 0, fontSize: 14, fontWeight: 500, color: "#ef4444" }}>
              Unable to preview document
            </p>
            <p style={{ margin: 0, fontSize: 12 }}>
              The PDF could not be loaded. The file may be missing or inaccessible.
            </p>
            {directOpenUrl && (
              <a
                href={directOpenUrl}
                target="_blank"
                rel="noreferrer"
                onClick={handleOpenDirectly}
                style={{
                  marginTop: 8,
                  fontSize: 12,
                  color: "#6366f1",
                  textDecoration: "underline",
                }}
              >
                Try opening directly
              </a>
            )}
          </div>
        ) : resolvedPdfUrl ? (
          <div style={{ display: "flex", justifyContent: "center", padding: 16 }}>
            <Document
              file={pdfFile || directOpenUrl}
              onLoadSuccess={handleLoadSuccess}
              onLoadError={handleLoadError}
              loading={
                <div style={{ padding: 40, textAlign: "center", color: "#6b6b7b", fontSize: 13 }}>
                  Loading...
                </div>
              }
              error={
                <div style={{ padding: 40, textAlign: "center", color: "#ef4444", fontSize: 13 }}>
                  Failed to load document.
                </div>
              }
            >
              <Page
                pageNumber={currentPage}
                renderTextLayer={true}
                renderAnnotationLayer={true}
                width={Math.min(380, window.innerWidth * 0.35)}
                customTextRenderer={customTextRenderer}
              />
            </Document>
          </div>
        ) : (
          /* No URL fallback */
          <div
            style={{
              display: "flex",
              flexDirection: "column",
              alignItems: "center",
              justifyContent: "center",
              height: "100%",
              gap: 8,
              color: "#6b6b7b",
              padding: 32,
            }}
          >
            <FileText size={36} style={{ opacity: 0.3 }} />
            <p style={{ margin: 0, fontSize: 13 }}>Cannot preview document.</p>
            <p style={{ margin: 0, fontSize: 12 }}>The underlying file URL is missing.</p>
          </div>
        )}
      </div>

      {/* Page navigation */}
      {numPages && numPages > 1 ? (
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            gap: 12,
            padding: "8px 14px",
            borderTop: "1px solid rgba(255,255,255,0.06)",
            flexShrink: 0,
          }}
        >
          <button
            onClick={() => setCurrentPage((page) => Math.max(1, page - 1))}
            disabled={currentPage <= 1}
            style={{
              width: 28,
              height: 28,
              borderRadius: 6,
              border: "none",
              background: "transparent",
              color: currentPage <= 1 ? "#4a4a5a" : "#8e8ea0",
              display: "grid",
              placeItems: "center",
              cursor: currentPage <= 1 ? "default" : "pointer",
            }}
          >
            <ChevronLeft size={16} />
          </button>
          <span style={{ fontSize: 12, color: "#8e8ea0" }}>
            {currentPage} / {numPages}
          </span>
          <button
            onClick={() => setCurrentPage((page) => Math.min(numPages, page + 1))}
            disabled={currentPage >= numPages}
            style={{
              width: 28,
              height: 28,
              borderRadius: 6,
              border: "none",
              background: "transparent",
              color: currentPage >= numPages ? "#4a4a5a" : "#8e8ea0",
              display: "grid",
              placeItems: "center",
              cursor: currentPage >= numPages ? "default" : "pointer",
            }}
          >
            <ChevronRight size={16} />
          </button>
        </div>
      ) : null}
    </div>
  );
}
