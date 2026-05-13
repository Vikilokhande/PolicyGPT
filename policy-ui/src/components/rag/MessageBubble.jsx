import { memo } from "react";
import SourceChips from "./SourceChips";

/**
 * Build structured source objects from a message's metadata.
 * The backend sends: message.documentName, message.documentId, message.pageNumber,
 * message.sources (string[] or object[]), message.highlightedPdfPath, message.sourceLink.
 */
function buildStructuredSources(message) {
  const structured = [];
  // Extract answer text for PDF highlighting
  const answerText = typeof message.content === "string" ? message.content : "";
  const messageDocumentId = message.documentId || "";
  const fallbackFileUrl = messageDocumentId ? `/documents/${messageDocumentId}/file` : "";
  const fallbackUrl = message.sourceLink || message.highlightedPdfPath || fallbackFileUrl;

  // If sources is an array of objects already, use them directly
  if (Array.isArray(message.sources) && message.sources.length > 0) {
    message.sources.forEach((source) => {
      if (typeof source === "object" && source !== null) {
        const sourceDocumentId =
          source.document_id ||
          source.documentId ||
          messageDocumentId ||
          "";
        const sourceFileUrl =
          source.file_url ||
          source.fileUrl ||
          (sourceDocumentId ? `/documents/${sourceDocumentId}/file` : "") ||
          fallbackFileUrl;
        const sourceUrl =
          source.url ||
          source.file_url ||
          source.fileUrl ||
          source.source_link ||
          source.sourceLink ||
          source.highlighted_pdf_path ||
          source.highlightedPdfPath ||
          sourceFileUrl ||
          fallbackUrl;

        structured.push({
          ...source,
          document_id: sourceDocumentId,
          documentId: sourceDocumentId,
          file_url: sourceFileUrl,
          fileUrl: sourceFileUrl,
          url: sourceUrl,
          source_link: source.source_link || source.sourceLink || message.sourceLink || "",
          sourceLink: source.sourceLink || source.source_link || message.sourceLink || "",
          highlighted_pdf_path:
            source.highlighted_pdf_path ||
            source.highlightedPdfPath ||
            message.highlightedPdfPath ||
            sourceUrl ||
            "",
          highlightedPdfPath:
            source.highlightedPdfPath ||
            source.highlighted_pdf_path ||
            message.highlightedPdfPath ||
            sourceUrl ||
            "",
          text: source.text || source.chunk_text || answerText,
        });
      } else if (typeof source === "string" && source.trim()) {
        // String source — enrich with message-level metadata (both naming conventions)
        structured.push({
          name: source.split(/[/\\]/).pop() || source,
          page: message.pageNumber || 1,
          document_id: messageDocumentId,
          documentId: messageDocumentId,
          // Pass both camelCase and snake_case so SourceChips.normalizeSource finds the URL
          url: fallbackUrl,
          file_url: fallbackFileUrl,
          fileUrl: fallbackFileUrl,
          source_link: message.sourceLink || "",
          sourceLink: message.sourceLink || "",
          highlighted_pdf_path: message.highlightedPdfPath || "",
          highlightedPdfPath: message.highlightedPdfPath || "",
          text: answerText,
        });
      }
    });
  }

  // If no sources but we have documentName metadata, create one
  if (structured.length === 0 && message.documentName) {
    structured.push({
      name: message.documentName,
      page: message.pageNumber || 1,
      document_id: messageDocumentId,
      documentId: messageDocumentId,
      url: fallbackUrl,
      file_url: fallbackFileUrl,
      fileUrl: fallbackFileUrl,
      highlighted_pdf_path: message.highlightedPdfPath || "",
      source_link: message.sourceLink || "",
      text: answerText,
    });
  }

  return structured;
}

const MessageBubble = memo(function MessageBubble({ message, onSelectDocument }) {
  const isUser = message.role === "user";

  if (isUser) {
    return (
      <div style={{ display: "flex", justifyContent: "flex-end", padding: "8px 0" }}>
        <div
          style={{
            background: "#2f2f2f",
            color: "#ececf1",
            padding: "12px 18px",
            borderRadius: "20px 20px 4px 20px",
            maxWidth: "70%",
            fontSize: 15,
            lineHeight: 1.6,
          }}
        >
          {message.content}
        </div>
      </div>
    );
  }

  const structuredSources = buildStructuredSources(message);
  const hasRenderableAnswer = Boolean(String(message.content || "").trim());
  const shouldRenderSources =
    !isUser &&
    hasRenderableAnswer &&
    message.status !== "streaming" &&
    message.status !== "error" &&
    structuredSources.length > 0;

  // Assistant message — Claude-style full-width with avatar
  return (
    <div style={{ display: "flex", gap: 12, padding: "16px 0" }}>
      {/* Avatar */}
      <div
        style={{
          width: 28,
          height: 28,
          borderRadius: 8,
          background: "rgba(255,255,255,0.06)",
          display: "grid",
          placeItems: "center",
          flexShrink: 0,
          marginTop: 2,
        }}
      >
        <span style={{ color: "#ececf1", fontWeight: 600, fontSize: 12 }}>D</span>
      </div>

      {/* Content */}
      <div style={{ flex: 1, minWidth: 0 }}>
        <div
          style={{
            color: "#d1d5db",
            fontSize: 15,
            lineHeight: 1.7,
            whiteSpace: "pre-wrap",
          }}
        >
          {message.content}
        </div>

        {shouldRenderSources ? (
          <SourceChips sources={structuredSources} onSelectDocument={onSelectDocument} />
        ) : null}
      </div>
    </div>
  );
});

export default MessageBubble;
