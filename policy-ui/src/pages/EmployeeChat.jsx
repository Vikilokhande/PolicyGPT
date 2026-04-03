import { Bot, FileText, Search } from "lucide-react";
import ChatInput from "../chat/ChatInput";
import ChatMessage from "../chat/ChatMessage";
import StatusBadge from "../ui/StatusBadge";

const starterPrompts = [
  "Summarize our leave policy.",
  "What travel reimbursement rules apply?",
  "What does my uploaded document say about approvals?",
];

export default function EmployeeChat({
  session,
  messages,
  busy,
  onSend,
  searchScope,
  onChangeScope,
  activeDocument,
  documents,
  onSelectDocument,
  searchValue,
  onOpenUpload,
  role = "employee",
  canUpload = false,
  quickActions = [],
}) {
  const visibleMessages = messages || session?.messages || [];
  const visibleDocuments =
    role === "employee"
      ? documents.filter((document) => document.origin === "upload")
      : documents;
  const latestContextMessage = [...visibleMessages]
    .reverse()
    .find(
      (message) =>
        message.role === "assistant" &&
        (message.documentName || message.documentId || message.sources?.length)
    );
  const sourceItems = Array.from(
    new Set(
      [
        ...(latestContextMessage?.sources || []),
        latestContextMessage?.documentName || "",
      ].filter(Boolean)
    )
  );

  return (
    <div className="chatPage">
      <div className="chatPanel">
        <div className="chatToolbar">
          <div className="documentIndicator documentIndicatorPrimary">
            <Search size={14} />
            <span>
              {activeDocument
                ? `Active document: ${activeDocument.name}`
                : "Chatting across policies and indexed documents"}
            </span>
          </div>
        </div>

        <div className="chatScroller">
          {visibleMessages.length === 0 ? (
            <div className="emptyHero">
              <div className="emptyHeroBadge">DockTalk Assistant</div>
              {searchValue ? (
                <>
                  <h1>No matching chat results.</h1>
                  <p>Try a different search term or clear the search bar to see the full conversation.</p>
                </>
              ) : (
                <>
                  <h1>Ask about policies or a temporary PDF.</h1>
                  <p>
                    Start with company policies, your uploaded document, or both. Uploading a PDF makes
                    it available for chat without changing the backend workflow.
                  </p>
                  <div className="promptGrid">
                    {starterPrompts.map((prompt) => (
                      <button key={prompt} type="button" className="promptCard" onClick={() => onSend(prompt)}>
                        <Bot size={16} />
                        <span>{prompt}</span>
                      </button>
                    ))}
                  </div>
                  {quickActions.length ? (
                    <div className="promptGrid">
                      {quickActions.map((action) => (
                        <button
                          key={action.label}
                          type="button"
                          className="promptCard"
                          onClick={() => onSend(action.prompt)}
                        >
                          <Bot size={16} />
                          <span>{action.label}</span>
                        </button>
                      ))}
                    </div>
                  ) : null}
                </>
              )}
            </div>
          ) : (
            visibleMessages.map((message, index) => {
              const previousUserMessage = [...visibleMessages]
                .slice(0, index)
                .reverse()
                .find((candidate) => candidate.role === "user");

              return (
                <ChatMessage
                  key={message.id}
                  message={message}
                  onRegenerate={
                    !busy && message.role === "assistant" && previousUserMessage
                      ? () => onSend(previousUserMessage.content)
                      : null
                  }
                />
              );
            })
          )}

          {busy ? <div className="typingHint">DockTalk is reading your documents...</div> : null}
        </div>

        <div className="chatDock">
          <ChatInput
            onSend={onSend}
            disabled={busy}
            searchScope={searchScope}
            onChangeScope={onChangeScope}
            onOpenUpload={onOpenUpload}
            canUpload={canUpload}
          />
        </div>
      </div>

      <aside className="chatRail">
        <div className="sectionHeading">
          <div>
            <h3>Document context</h3>
            <p>{searchValue ? "Filtered by the top search bar." : "Scope, sources, and relevant documents."}</p>
          </div>
        </div>

        <div className="railList">
          <div className="emptyStateCard contextCard">
            <strong>Current scope</strong>
            <div className="sourceStrip">
              <StatusBadge status={searchScope === "my-document" ? "embedded" : "processing"}>
                {searchScope === "all"
                  ? "All documents"
                  : searchScope === "company"
                    ? "Policy search"
                    : "My document"}
              </StatusBadge>
            </div>
            <span>
              {activeDocument
                ? `Active document: ${activeDocument.name}`
                : "No specific document selected for this conversation."}
            </span>
          </div>

          {quickActions.length ? (
            <div className="emptyStateCard">
              <strong>Quick actions</strong>
              <div className="inlineList">
                {quickActions.map((action) => (
                  <button
                    key={action.label}
                    type="button"
                    className="softActionButton"
                    onClick={() => onSend(action.prompt)}
                  >
                    {action.label}
                  </button>
                ))}
              </div>
            </div>
          ) : null}

          {sourceItems.length ? (
            <div className="emptyStateCard contextCard">
              <strong>Latest cited sources</strong>
              <div className="contextSourceList">
                {sourceItems.map((source) => (
                  <div key={`${session?.id || "session"}-${source}`} className="contextSourceItem">
                    <FileText size={14} />
                    <span>{source}</span>
                  </div>
                ))}
              </div>
            </div>
          ) : null}

          {visibleDocuments.length ? (
            <div className="emptyStateCard contextCard">
              <strong>{role === "employee" ? "Available documents" : "Available sources"}</strong>
              <div className="contextDocumentList">
                {visibleDocuments.map((document) => (
                  <button
                    key={document.id}
                    type="button"
                    className={`documentPill ${
                      activeDocument?.documentId === document.documentId ? "documentPillActive" : ""
                    }`}
                    onClick={() => onSelectDocument(document.documentId)}
                  >
                    <FileText size={16} />
                    <div>
                      <span>{document.name}</span>
                      <small>
                        {(document.status || "ready").replace(/^\w/, (value) => value.toUpperCase())}
                        {document.chunkCount ? ` - ${document.chunkCount} chunks` : ""}
                      </small>
                    </div>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="emptyStateCard">
              <strong>{role === "employee" ? "No uploaded documents" : "No indexed documents"}</strong>
              <span>
                {role === "employee"
                  ? "Upload a PDF to enable focused document chat."
                  : "Policies and uploaded documents will appear here for assistant search."}
              </span>
            </div>
          )}
        </div>
      </aside>
    </div>
  );
}
