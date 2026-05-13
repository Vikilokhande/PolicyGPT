import { useEffect, useMemo, useRef } from "react";
import PdfPreview from "./PdfPreview";
import Header from "./Header";
import ChatInput from "./ChatInput";

function getSourceLabel(source) {
  if (typeof source === "string") {
    return source.split(/[\\/]/).pop() || source;
  }

  if (source && typeof source === "object") {
    const value =
      source.document_name ||
      source.documentName ||
      source.title ||
      source.name ||
      source.source ||
      "";
    return value ? String(value).split(/[\\/]/).pop() || String(value) : "Document";
  }

  return "Document";
}

function formatTime(value) {
  if (!value) {
    return "";
  }

  return new Date(value).toLocaleTimeString([], {
    hour: "numeric",
    minute: "2-digit",
  });
}

function TypingIndicator() {
  return (
    <div className="messageRow">
      <div className="messageBubble messageBubbleAssistant messageBubbleTyping">
        <span />
        <span />
        <span />
      </div>
    </div>
  );
}

function EmptyState({ onUsePrompt }) {
  const prompts = [
    "What is the leave policy for employees?",
    "Summarize the reimbursement rules in the uploaded policy.",
    "Which document mentions confidential access requirements?",
  ];

  return (
    <div className="chatEmptyState">
      <h2>Ask the assistant anything about your policy library</h2>
      <p>
        Conversations stay organized in the sidebar while your documents and tools
        remain accessible on the right.
      </p>
      <div className="promptGrid">
        {prompts.map((prompt) => (
          <button
            key={prompt}
            type="button"
            className="promptCard"
            onClick={() => onUsePrompt(prompt)}
          >
            {prompt}
          </button>
        ))}
      </div>
    </div>
  );
}

function Message({ message }) {
  const isUser = message.role === "user";

  return (
    <div className={`messageRow ${isUser ? "messageRowUser" : ""}`}>
      <article
        className={`messageBubble ${
          isUser ? "messageBubbleUser" : "messageBubbleAssistant"
        }`}
      >
        <div className="messageMeta">
          <span>{isUser ? "You" : "Assistant"}</span>
          <time>{formatTime(message.timestamp)}</time>
        </div>

        <div className="messageContent">{message.content || "Thinking..."}</div>

        {!isUser && message.sources?.length ? (
          <div className="messageSources">
            {message.sources.map((source, index) => (
              <span key={`${message.id}-${getSourceLabel(source)}-${index}`} className="sourceChip">
                {getSourceLabel(source)}
              </span>
            ))}
          </div>
        ) : null}

        {!isUser && (message.documentName || message.pageNumber) ? (
          <div className="messageDetails">
            {message.documentName ? (
              <span className="detailChip">{message.documentName}</span>
            ) : null}
            {message.pageNumber ? (
              <span className="detailChip">Page {message.pageNumber}</span>
            ) : null}
          </div>
        ) : null}

        {!isUser ? (
          <PdfPreview
            highlightedPdfPath={message.highlightedPdfPath}
            pageNumber={message.pageNumber}
            highlightBoxes={message.highlightBoxes}
          />
        ) : null}
      </article>
    </div>
  );
}

export default function ChatWindow({
  title,
  subtitle,
  session,
  draft,
  onDraftChange,
  onSend,
  onUsePrompt,
  isBusy,
}) {
  const bottomRef = useRef(null);
  const messages = useMemo(() => session?.messages || [], [session?.messages]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [isBusy, messages]);

  const messageCount = messages.length;

  const sessionUpdatedAt = useMemo(() => {
    if (messages.length) {
      return messages[messages.length - 1].timestamp;
    }

    return session?.updatedAt;
  }, [messages, session?.updatedAt]);

  return (
    <section className="chatWorkspace cardPanel">
      <Header
        title={title}
        subtitle={subtitle}
        sessionTitle={session?.title}
        sessionUpdatedAt={sessionUpdatedAt}
        messageCount={messageCount}
        isBusy={isBusy}
      />

      <div className="chatScrollArea">
        {messages.length === 0 ? (
          <EmptyState onUsePrompt={onUsePrompt} />
        ) : (
          messages.map((message) => <Message key={message.id} message={message} />)
        )}

        {isBusy ? <TypingIndicator /> : null}
        <div ref={bottomRef} />
      </div>

      <div className="chatComposerShell">
        <ChatInput
          value={draft}
          onChange={onDraftChange}
          onSend={onSend}
          disabled={isBusy}
        />
      </div>
    </section>
  );
}
