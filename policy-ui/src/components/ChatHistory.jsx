import { useMemo, useState } from "react";
import { getSessionPreview, searchSessions } from "../services/chatService";

function formatDate(value) {
  if (!value) {
    return "";
  }

  return new Date(value).toLocaleDateString([], {
    month: "short",
    day: "numeric",
  });
}

export default function ChatHistory({
  sessions,
  activeSessionId,
  searchTerm,
  onSearchChange,
  onSelectSession,
  onRenameSession,
  onDeleteSession,
}) {
  const [editingId, setEditingId] = useState("");
  const [draftTitle, setDraftTitle] = useState("");

  const visibleSessions = useMemo(
    () => searchSessions(sessions, searchTerm),
    [searchTerm, sessions]
  );

  return (
    <div className="sidebarSection">
      <div className="sidebarSectionHeader">
        <h2>Chats</h2>
        <span>{sessions.length}</span>
      </div>

      <label className="searchField">
        <span>Search chats</span>
        <input
          value={searchTerm}
          onChange={(event) => onSearchChange(event.target.value)}
          placeholder="Find a conversation"
        />
      </label>

      <div className="chatHistoryList">
        {!visibleSessions.length ? (
          <div className="sidebarEmptyState">
            <strong>No chats found</strong>
            <p>Try another keyword or start a new conversation.</p>
          </div>
        ) : null}

        {visibleSessions.map((session) => {
          const isActive = session.id === activeSessionId;
          const isEditing = session.id === editingId;

          return (
            <div
              key={session.id}
              className={`chatHistoryItem ${isActive ? "chatHistoryItemActive" : ""}`}
            >
              <button
                type="button"
                className="chatHistoryButton"
                onClick={() => onSelectSession(session.id)}
              >
                {isEditing ? (
                  <input
                    autoFocus
                    className="historyTitleInput"
                    value={draftTitle}
                    onChange={(event) => setDraftTitle(event.target.value)}
                    onClick={(event) => event.stopPropagation()}
                    onBlur={() => {
                      onRenameSession(session.id, draftTitle);
                      setEditingId("");
                    }}
                    onKeyDown={(event) => {
                      if (event.key === "Enter") {
                        onRenameSession(session.id, draftTitle);
                        setEditingId("");
                      }

                      if (event.key === "Escape") {
                        setEditingId("");
                      }
                    }}
                  />
                ) : (
                  <strong>{session.title}</strong>
                )}
                <p>{getSessionPreview(session)}</p>
                <span>{formatDate(session.updatedAt)}</span>
              </button>

              <div className="chatHistoryActions">
                <button
                  type="button"
                  className="iconButton"
                  onClick={() => {
                    setEditingId(session.id);
                    setDraftTitle(session.title);
                  }}
                  aria-label={`Rename ${session.title}`}
                >
                  Rename
                </button>
                <button
                  type="button"
                  className="iconButton dangerText"
                  onClick={() => onDeleteSession(session.id)}
                  aria-label={`Delete ${session.title}`}
                >
                  Delete
                </button>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
