import { useMemo, useState } from "react";
import {
  getFirstQuestionPreview,
  getSessionContextLabel,
  getSessionPreview,
  searchSessions,
} from "../services/chatService";
import IconButton from "../ui/IconButton";

function getGroupLabel(timestamp) {
  const target = new Date(timestamp || Date.now());
  const now = new Date();
  const today = new Date(now.getFullYear(), now.getMonth(), now.getDate());
  const date = new Date(target.getFullYear(), target.getMonth(), target.getDate());
  const diffDays = Math.floor((today - date) / 86400000);

  if (diffDays <= 0) {
    return "Today";
  }

  if (diffDays === 1) {
    return "Yesterday";
  }

  if (diffDays <= 7) {
    return "Last week";
  }

  return "Older";
}

function groupSessions(sessions) {
  return sessions.reduce((groups, session) => {
    const label = getGroupLabel(session.updatedAt);

    if (!groups[label]) {
      groups[label] = [];
    }

    groups[label].push(session);
    return groups;
  }, {});
}

function formatSessionTime(timestamp) {
  if (!timestamp) {
    return "";
  }

  const value = new Date(timestamp);
  const now = new Date();
  const sameDay = value.toDateString() === now.toDateString();

  return value.toLocaleString([], {
    month: sameDay ? undefined : "short",
    day: sameDay ? undefined : "numeric",
    hour: "numeric",
    minute: "2-digit",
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
  collapsed,
}) {
  const [editingId, setEditingId] = useState("");
  const [draftTitle, setDraftTitle] = useState("");

  const visibleSessions = useMemo(
    () => searchSessions(sessions, searchTerm),
    [searchTerm, sessions]
  );

  const groupedSessions = useMemo(() => groupSessions(visibleSessions), [visibleSessions]);

  if (collapsed) {
    return (
      <div className="sidebarHistory sidebarHistoryCollapsed">
        {visibleSessions.map((session) => (
          <button
            key={session.id}
            type="button"
            className={`historyDot ${session.id === activeSessionId ? "historyDotActive" : ""}`}
            onClick={() => onSelectSession(session.id)}
            title={session.title}
            aria-label={session.title}
          >
            {session.title.charAt(0).toUpperCase()}
          </button>
        ))}
      </div>
    );
  }

  return (
    <div className="sidebarHistory">
      <div className="sidebarSearch">
        <input
          value={searchTerm}
          onChange={(event) => onSearchChange(event.target.value)}
          placeholder="Search chats"
        />
      </div>

      <div className="historyGroups">
        {Object.keys(groupedSessions).length === 0 ? (
          <div className="emptyMiniState">
            <strong>No matching chats</strong>
            <p>Try another keyword or start a new chat.</p>
          </div>
        ) : null}

        {Object.entries(groupedSessions).map(([label, items]) => (
          <section key={label} className="historyGroup">
            <h3>{label}</h3>
            <div className="historyGroupList">
              {items.map((session) => {
                const active = session.id === activeSessionId;
                const editing = session.id === editingId;

                return (
                  <div
                    key={session.id}
                    className={`historyItem ${active ? "historyItemActive" : ""}`}
                  >
                    <button
                      type="button"
                      className="historyItemButton"
                      onClick={() => onSelectSession(session.id)}
                    >
                      {editing ? (
                        <input
                          className="historyRenameInput"
                          autoFocus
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
                        <>
                          <div className="historyItemMeta">
                            <strong>{getFirstQuestionPreview(session)}</strong>
                            <time>{formatSessionTime(session.updatedAt || session.last_updated)}</time>
                          </div>
                          <span>{getSessionPreview(session)}</span>
                          {getSessionContextLabel(session) ? (
                            <small className="historyContextTag">{getSessionContextLabel(session)}</small>
                          ) : null}
                        </>
                      )}
                    </button>

                    {!editing ? (
                      <div className="historyItemActions">
                        <IconButton
                          icon="edit"
                          label="Rename chat"
                          compact
                          quiet
                          onClick={() => {
                            setEditingId(session.id);
                            setDraftTitle(session.title);
                          }}
                        />
                        <IconButton
                          icon="delete"
                          label="Delete chat"
                          compact
                          quiet
                          onClick={() => onDeleteSession(session.id)}
                        />
                      </div>
                    ) : null}
                  </div>
                );
              })}
            </div>
          </section>
        ))}
      </div>
    </div>
  );
}
