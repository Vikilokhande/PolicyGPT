import { Bot, Check, Copy, ExternalLink, FileText, RotateCcw, UserRound, X } from "lucide-react";
import { memo, useCallback, useEffect, useState } from "react";
import { buildPdfUrl, openPdfInNewTab } from "../services/pdfAccess";

function formatTime(timestamp) {
  if (!timestamp) {
    return "";
  }

  return new Date(timestamp).toLocaleTimeString([], {
    hour: "numeric",
    minute: "2-digit",
  });
}

function formatFileSize(bytes) {
  if (!bytes) return null;
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function SourceCard({ source, documentName, documentId, pageNumber, sourceLink, fileSize }) {
  const sourceObject = source && typeof source === "object" ? source : null;
  const displayName =
    (sourceObject?.document_name ||
      sourceObject?.documentName ||
      sourceObject?.title ||
      (typeof source === "string" ? source.split(/[/\\]/).pop() : "")) ||
    documentName ||
    "Document";
  const resolvedDocumentId =
    sourceObject?.document_id ||
    sourceObject?.documentId ||
    documentId ||
    "";
  const resolvedPageNumber =
    sourceObject?.page ??
    sourceObject?.pageNumber ??
    pageNumber ??
    null;
  const resolvedSourceLink = buildPdfUrl(
    sourceObject?.highlighted_pdf_path ||
      sourceObject?.highlightedPdfPath ||
      sourceObject?.source_link ||
      sourceObject?.sourceLink ||
      sourceObject?.file_url ||
      sourceObject?.fileUrl ||
      sourceLink ||
      ""
  );
  const handleOpenSource = async (event) => {
    event.preventDefault();
    if (!resolvedSourceLink) {
      return;
    }

    try {
      await openPdfInNewTab(resolvedSourceLink);
    } catch (error) {
      console.error("[ChatMessage] Failed to open source document:", resolvedSourceLink, error);
    }
  };

  return (
    <div className="sourceCard">
      <div className="sourceCardHead">
        <div className="sourceCardIcon">
          <FileText size={14} />
        </div>
        <span className="sourceCardName" title={displayName}>
          {displayName}
        </span>
        {resolvedSourceLink && (
          <a
            href={resolvedSourceLink}
            target="_blank"
            rel="noreferrer"
            onClick={handleOpenSource}
            style={{
              display: "inline-flex",
              alignItems: "center",
              color: "var(--text-muted)",
              padding: "2px 6px",
              borderRadius: 6,
              fontSize: 11,
              border: "1px solid var(--border)",
              background: "rgba(148,163,184,0.06)",
              gap: 4,
              textDecoration: "none",
              flexShrink: 0,
            }}
            title="Open source file"
          >
            <ExternalLink size={11} />
            Open
          </a>
        )}
      </div>
      {(resolvedDocumentId || resolvedPageNumber || fileSize) && (
        <div className="sourceCardMeta">
          {resolvedPageNumber && <span>Page {resolvedPageNumber}</span>}
          {resolvedDocumentId && <span>ID: {resolvedDocumentId}</span>}
          {fileSize && <span>{formatFileSize(fileSize)}</span>}
        </div>
      )}
    </div>
  );
}

function MessageStatus({ status }) {
  if (status === "complete") {
    return (
      <span className="messageStatusIcon messageStatusComplete" title="Delivered">
        <Check size={11} />
      </span>
    );
  }

  if (status === "error") {
    return (
      <span className="messageStatusIcon messageStatusError" title="Error">
        <X size={11} />
      </span>
    );
  }

  if (status === "streaming") {
    return (
      <span className="messageStatusIcon messageStatusStreaming" title="Generating...">
        .
      </span>
    );
  }

  return null;
}

function ChatMessage({ message, onRegenerate }) {
  const isUser = message.role === "user";
  const [expanded, setExpanded] = useState(false);
  const [copied, setCopied] = useState(false);
  const [visible, setVisible] = useState(false);
  const sourceLink = buildPdfUrl(message.sourceLink || message.highlightedPdfPath);
  const hasSources = !isUser && (message.sources?.length || message.documentName);

  useEffect(() => {
    const frame = window.requestAnimationFrame(() => setVisible(true));
    return () => window.cancelAnimationFrame(frame);
  }, []);

  const handleCopy = useCallback(() => {
    navigator.clipboard?.writeText(message.content || "").then(() => {
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    });
  }, [message.content]);

  return (
    <article
      className={`messageRow ${isUser ? "messageRowUser" : ""}`}
      style={{
        maxWidth: 900,
        margin: "0 auto 20px",
        opacity: visible ? 1 : 0,
        transform: visible ? "translateY(0)" : "translateY(8px)",
        transition: "opacity 0.22s ease, transform 0.22s ease",
      }}
    >
      <div
        className="messageAvatar"
        style={{
          width: 32,
          height: 32,
          borderRadius: 10,
          display: "grid",
          placeItems: "center",
          flexShrink: 0,
          background: isUser
            ? "linear-gradient(135deg, rgba(79, 140, 255, 0.22), rgba(38, 198, 195, 0.14))"
            : "rgba(148, 163, 184, 0.09)",
          border: "1px solid rgba(255,255,255,0.06)",
        }}
      >
        {isUser ? <UserRound size={15} /> : <Bot size={15} />}
      </div>

      <div
        className={`messageBubble ${isUser ? "messageBubbleUser" : ""}`}
        style={{
          maxWidth: 740,
          border: "1px solid",
          borderColor: isUser ? "rgba(79, 140, 255, 0.22)" : "rgba(255,255,255,0.06)",
          background: isUser
            ? "linear-gradient(135deg, rgba(79, 140, 255, 0.18), rgba(38, 198, 195, 0.12))"
            : "rgba(255, 255, 255, 0.03)",
          padding: "14px 18px",
          borderRadius: isUser ? "22px 22px 8px 22px" : "22px 22px 22px 8px",
          boxShadow: isUser
            ? "0 4px 20px rgba(79, 140, 255, 0.10)"
            : "0 2px 12px rgba(0,0,0,0.14)",
        }}
      >
        <div className="messageHeader">
          <div>
            <strong style={{ fontSize: 13, letterSpacing: "-0.01em" }}>
              {isUser ? "You" : "DockTalk Assistant"}
            </strong>
            <span style={{ marginLeft: 8, fontSize: 11 }}>
              {formatTime(message.timestamp)}
              {!isUser && <MessageStatus status={message.status} />}
            </span>
          </div>

          {!isUser && (
            <div className="messageActions">
              <button
                type="button"
                className="iconButton iconButtonSmall"
                onClick={handleCopy}
                title={copied ? "Copied!" : "Copy response"}
                style={{ color: copied ? "var(--color-success)" : undefined }}
              >
                {copied ? <Check size={13} /> : <Copy size={13} />}
              </button>

              {hasSources && (
                <button
                  type="button"
                  className="iconButton iconButtonSmall"
                  onClick={() => setExpanded((current) => !current)}
                  title={expanded ? "Hide sources" : "Show sources"}
                  style={{
                    color: expanded ? "var(--blue)" : undefined,
                    borderColor: expanded ? "rgba(79,140,255,0.24)" : undefined,
                    background: expanded ? "rgba(79,140,255,0.10)" : undefined,
                  }}
                >
                  <FileText size={13} />
                </button>
              )}

              <button
                type="button"
                className="iconButton iconButtonSmall"
                onClick={() => onRegenerate?.()}
                disabled={!onRegenerate}
                title="Regenerate response"
              >
                <RotateCcw size={13} />
              </button>
            </div>
          )}
        </div>

        <div className="messageContent" style={{ marginTop: 8 }}>
          {message.content || (message.status === "streaming" ? "" : "Processing response...")}
        </div>

        {hasSources && (
          <>
            <button
              type="button"
              onClick={() => setExpanded((c) => !c)}
              style={{
                marginTop: 10,
                display: "inline-flex",
                alignItems: "center",
                gap: 6,
                padding: "3px 8px",
                borderRadius: 999,
                border: "1px solid var(--border)",
                background: "rgba(148,163,184,0.06)",
                color: "var(--text-muted)",
                fontSize: 11,
                cursor: "pointer",
              }}
            >
              <FileText size={11} />
              {expanded ? "Hide" : "View"} sources
              {message.sources?.length ? ` (${message.sources.length})` : ""}
            </button>

            {expanded && (
              <div style={{ display: "flex", flexDirection: "column", gap: 6, marginTop: 10 }}>
                {(message.sources || []).map((source, idx) => (
                  <SourceCard
                    key={`${message.id}-src-${idx}`}
                    source={source}
                  />
                ))}
                {message.documentName && (
                  <SourceCard
                    source={message.documentName}
                    documentId={message.documentId}
                    pageNumber={message.pageNumber}
                    sourceLink={sourceLink}
                  />
                )}
              </div>
            )}
          </>
        )}
      </div>
    </article>
  );
}

export default memo(ChatMessage);
