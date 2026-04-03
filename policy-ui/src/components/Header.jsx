function formatTimestamp(value) {
  if (!value) {
    return "Just now";
  }

  return new Date(value).toLocaleString([], {
    month: "short",
    day: "numeric",
    hour: "numeric",
    minute: "2-digit",
  });
}

export default function Header({
  title,
  subtitle,
  sessionTitle,
  sessionUpdatedAt,
  messageCount,
  isBusy,
}) {
  return (
    <div className="workspaceHeader">
      <div>
        <p className="workspaceEyebrow">AI Policy Assistant</p>
        <h1>{title}</h1>
        <p className="workspaceSubtitle">{subtitle}</p>
      </div>

      <div className="workspaceMeta">
        <div className="workspaceMetaCard">
          <span className="workspaceMetaLabel">Active chat</span>
          <strong>{sessionTitle || "New chat"}</strong>
          <small>Updated {formatTimestamp(sessionUpdatedAt)}</small>
        </div>
        <div className="workspaceMetaCard">
          <span className="workspaceMetaLabel">Messages</span>
          <strong>{messageCount}</strong>
          <small>{isBusy ? "Assistant is responding" : "Ready for your next query"}</small>
        </div>
      </div>
    </div>
  );
}
