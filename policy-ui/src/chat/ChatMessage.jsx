import { Bot, Copy, FileText, RotateCcw, UserRound } from "lucide-react";
import { memo, useEffect, useState } from "react";
import { API_BASE_URL } from "../services/api";

function formatTime(timestamp) {
  if (!timestamp) {
    return "";
  }

  return new Date(timestamp).toLocaleTimeString([], {
    hour: "numeric",
    minute: "2-digit",
  });
}

function buildPdfUrl(path) {
  if (!path) {
    return "";
  }

  if (path.startsWith("http://") || path.startsWith("https://")) {
    return path;
  }

  return `${API_BASE_URL}${path}`;
}

function ChatMessage({ message, onRegenerate }) {
  const isUser = message.role === "user";
  const [expanded, setExpanded] = useState(false);
  const [visible, setVisible] = useState(false);
  const sourceLink = buildPdfUrl(message.sourceLink || message.highlightedPdfPath);

  useEffect(() => {
    const frame = window.requestAnimationFrame(() => setVisible(true));
    return () => window.cancelAnimationFrame(frame);
  }, []);

  return (
    <article
      className={`messageRow ${isUser ? "messageRowUser" : ""}`}
      style={{
        maxWidth: 900,
        margin: "0 auto 24px",
        opacity: visible ? 1 : 0,
        transform: visible ? "translateY(0)" : "translateY(8px)",
        transition: "opacity 0.24s ease, transform 0.24s ease",
      }}
    >
      <div className="messageAvatar" style={{ background: isUser ? "rgba(79, 140, 255, 0.14)" : "rgba(148, 163, 184, 0.08)" }}>
        {isUser ? <UserRound size={16} /> : <Bot size={16} />}
      </div>

      <div
        className={`messageBubble ${isUser ? "messageBubbleUser" : ""}`}
        style={{
          maxWidth: 750,
          border: "none",
          boxShadow: "none",
          background: isUser ? "rgba(79, 140, 255, 0.16)" : "rgba(255, 255, 255, 0.03)",
          padding: "16px 18px",
          borderRadius: isUser ? "24px 24px 8px 24px" : "24px 24px 24px 8px",
        }}
      >
        <div className="messageHeader">
          <div>
            <strong>{isUser ? "You" : "DockTalk Assistant"}</strong>
            <span>{formatTime(message.timestamp)}</span>
          </div>
          {!isUser ? (
            <div className="messageActions">
              <button
                type="button"
                className="iconButton iconButtonSmall"
                onClick={() => navigator.clipboard?.writeText(message.content || "")}
                title="Copy response"
              >
                <Copy size={14} />
              </button>
              {message.sources?.length || message.documentName ? (
                <button
                  type="button"
                  className="iconButton iconButtonSmall"
                  onClick={() => setExpanded((current) => !current)}
                  title="Toggle sources"
                >
                  <FileText size={14} />
                </button>
              ) : null}
              <button
                type="button"
                className="iconButton iconButtonSmall"
                onClick={() => onRegenerate?.()}
                disabled={!onRegenerate}
                title="Regenerate response"
              >
                <RotateCcw size={14} />
              </button>
            </div>
          ) : null}
        </div>

        <div className="messageContent">{message.content || "Processing response..."}</div>

        {!isUser && (message.sources?.length || message.documentName) ? (
          <>
            <div className="sourceStrip" style={{ marginTop: 8 }}>
              <div className="sourceChip">
                <span>{expanded ? "Hide sources" : "View sources"}</span>
              </div>
            </div>

            {expanded ? (
              <div className="sourceDetails" style={{ paddingTop: 8 }}>
                {(message.sources || []).map((source) => (
                  <div key={`${message.id}-detail-${source}`} className="sourceDetailRow">
                    <strong>{source.split(/[\\/]/).pop()}</strong>
                  </div>
                ))}
                {message.documentName ? (
                  <div className="sourceDetailRow">
                    <strong>{message.documentName}</strong>
                    {message.documentId ? <span>Document ID: {message.documentId}</span> : null}
                    <span>{message.pageNumber ? `Page ${message.pageNumber}` : "Document reference"}</span>
                  </div>
                ) : null}
                {sourceLink ? (
                  <div className="sourceDetailRow">
                    <strong>Source link</strong>
                    <a className="previewLink" href={sourceLink} target="_blank" rel="noreferrer">
                      Open source
                    </a>
                  </div>
                ) : null}
              </div>
            ) : null}
          </>
        ) : null}
      </div>
    </article>
  );
}

export default memo(ChatMessage);
