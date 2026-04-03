import { Bot, Copy, FileText, RotateCcw, UserRound } from "lucide-react";
import { memo, useState } from "react";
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
  const sourceLink = buildPdfUrl(message.sourceLink || message.highlightedPdfPath);

  return (
    <article className={`messageRow ${isUser ? "messageRowUser" : ""}`}>
      <div className="messageAvatar">
        {isUser ? <UserRound size={16} /> : <Bot size={16} />}
      </div>

      <div className={`messageBubble ${isUser ? "messageBubbleUser" : ""}`}>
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
              <button
                type="button"
                className="iconButton iconButtonSmall"
                onClick={() => setExpanded((current) => !current)}
                title="Toggle sources"
              >
                <FileText size={14} />
              </button>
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
            <div className="sourceStrip">
              {(message.sources || []).slice(0, 2).map((source) => (
                <div key={`${message.id}-${source}`} className="sourceChip">
                  <span>{source.includes("upload") ? "Uploaded Doc" : "Policy Source"}</span>
                </div>
              ))}
              {message.documentName && !(message.sources || []).includes(message.documentName) ? (
                <div className="sourceChip">
                  <span>{message.documentName.includes("upload") ? "Uploaded Doc" : "Policy Source"}</span>
                </div>
              ) : null}
            </div>

            {expanded ? (
              <div className="sourceDetails">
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
