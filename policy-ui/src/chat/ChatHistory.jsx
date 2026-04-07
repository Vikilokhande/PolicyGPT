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

  return "Older";
}

function groupSessions(sessions) {
  return sessions.reduce((groups, session) => {
    const label = getGroupLabel(session.updatedAt || session.last_updated);

    if (!groups[label]) {
      groups[label] = [];
    }

    groups[label].push(session);
    return groups;
  }, {});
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
  const [hoveredId, setHoveredId] = useState("");
  const [pendingRenameId, setPendingRenameId] = useState("");
  const [pendingDeleteId, setPendingDeleteId] = useState("");
  const safeSessions = useMemo(() => (Array.isArray(sessions) ? sessions : []), [sessions]);

  const visibleSessions = useMemo(
    () => searchSessions(safeSessions, searchTerm),
    [safeSessions, searchTerm]
  );

  const groupedSessions = useMemo(() => groupSessions(visibleSessions), [visibleSessions]);

  async function commitRename(sessionId) {
    if (!draftTitle.trim() || pendingRenameId === sessionId) {
      setEditingId("");
      return;
    }

    setPendingRenameId(sessionId);
    const result = await onRenameSession?.(sessionId, draftTitle);
    setPendingRenameId("");

    if (result !== false) {
      setEditingId("");
    }
  }

  async function handleDelete(sessionId) {
    if (pendingDeleteId === sessionId) {
      return;
    }

    setPendingDeleteId(sessionId);
    await onDeleteSession?.(sessionId);
    setPendingDeleteId("");
  }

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
      <div
        className="sidebarSearch"
        style={{
          position: "sticky",
          top: 0,
          zIndex: 1,
          paddingBottom: 8,
          background: "linear-gradient(180deg, rgba(12, 18, 30, 0.98), rgba(12, 18, 30, 0.94))",
        }}
      >
        <input
          value={searchTerm}
          onChange={(event) => onSearchChange(event.target.value)}
          placeholder="Search conversations..."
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
                const renaming = session.id === pendingRenameId;
                const deleting = session.id === pendingDeleteId;
                const sessionBusy = renaming || deleting;

                return (
                  <div
                    key={session.id}
                    className={`historyItem ${active ? "historyItemActive" : ""}`}
                    onMouseEnter={() => setHoveredId(session.id)}
                    onMouseLeave={() => setHoveredId((current) => (current === session.id ? "" : current))}
                    style={{
                      width: "100%",
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      padding: "10px 12px",
                      borderRadius: 10,
                      gap: 10,
                      background: active
                        ? "rgba(255,255,255,.06)"
                        : hoveredId === session.id
                          ? "rgba(255,255,255,.04)"
                          : "rgba(148, 163, 184, 0.04)",
                    }}
                  >
                    <button
                      type="button"
                      className="historyItemButton"
                      onClick={() => onSelectSession(session.id)}
                      disabled={deleting}
                      style={{
                        flex: 1,
                        minWidth: 0,
                        overflow: "hidden",
                        gap: 4,
                      }}
                    >
                      {editing ? (
                        <input
                          className="historyRenameInput"
                          autoFocus
                          value={draftTitle}
                          disabled={renaming}
                          onChange={(event) => setDraftTitle(event.target.value)}
                          onClick={(event) => event.stopPropagation()}
                          onBlur={() => void commitRename(session.id)}
                          onKeyDown={(event) => {
                            if (event.key === "Enter") {
                              event.preventDefault();
                              void commitRename(session.id);
                            }

                            if (event.key === "Escape") {
                              setEditingId("");
                            }
                          }}
                        />
                      ) : (
                        <>
                          <div
                            className="historyItemMeta"
                            style={{
                              flex: 1,
                              justifyContent: "flex-start",
                              minWidth: 0,
                              overflow: "hidden",
                            }}
                          >
                            <strong
                              style={{
                                flex: 1,
                                minWidth: 0,
                                maxWidth: "70%",
                                fontSize: 14,
                                fontWeight: 500,
                                whiteSpace: "nowrap",
                                overflow: "hidden",
                                textOverflow: "ellipsis",
                              }}
                            >
                              {getFirstQuestionPreview(session)}
                            </strong>
                          </div>
                          <span
                            style={{
                              fontSize: 12,
                              opacity: 0.6,
                              whiteSpace: "nowrap",
                              minWidth: 0,
                              overflow: "hidden",
                              textOverflow: "ellipsis",
                            }}
                          >
                            {getSessionPreview(session)}
                          </span>
                          {getSessionContextLabel(session) ? (
                            <small className="historyContextTag">{getSessionContextLabel(session)}</small>
                          ) : null}
                        </>
                      )}
                    </button>

                    {!editing ? (
                      <div
                        className="historyItemActions"
                        style={{
                          display: "flex",
                          opacity: hoveredId === session.id || active || sessionBusy ? 1 : 0,
                          transition: "opacity 0.15s ease",
                          gap: 6,
                          flexShrink: 0,
                        }}
                      >
                        <IconButton
                          icon={renaming ? "spinner" : "edit"}
                          iconClassName={renaming ? "spin" : ""}
                          label="Rename chat"
                          title="Rename chat"
                          iconOnly
                          compact
                          quiet
                          disabled={sessionBusy}
                          onClick={() => {
                            setEditingId(session.id);
                            setDraftTitle(session.title);
                          }}
                          className="historyActionButton"
                        />
                        <IconButton
                          icon={deleting ? "spinner" : "delete"}
                          iconClassName={deleting ? "spin" : ""}
                          label="Delete chat"
                          title="Delete chat"
                          iconOnly
                          compact
                          quiet
                          disabled={sessionBusy}
                          onClick={() => void handleDelete(session.id)}
                          className="historyActionButton"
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
