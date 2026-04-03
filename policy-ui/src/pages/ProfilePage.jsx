export default function ProfilePage({ user, documents, requests, sessions }) {
  const queryCount = sessions.reduce(
    (count, session) => count + session.messages.filter((message) => message.role === "user").length,
    0
  );
  const visibleDocumentCount =
    ["admin", "management", "hr"].includes((user?.role || "").toLowerCase())
      ? documents.length
      : documents.filter((document) => document.origin === "upload").length;

  return (
    <div className="compactCenterPage">
      <section className="glassPanel formPanelCompact">
        <div className="profileHero">
        <div className="profileAvatar profileAvatarLarge">
          {(user?.name || user?.username || "D").charAt(0)}
        </div>
        <div>
          <h1>{user?.name || user?.username}</h1>
          <p>{user?.email || "Employee profile"}</p>
        </div>
        </div>

        <div className="formStack">
          <input className="fieldInput" value={user?.employee_id || ""} readOnly />
          <input className="fieldInput" value={user?.name || ""} readOnly />
          <input className="fieldInput" value={user?.email || ""} readOnly />
          <input className="fieldInput" value={user?.phone || ""} readOnly />
        </div>

        <div className="inlineList">
          <div className="miniStat">
            <span>Queries</span>
            <strong>{queryCount}</strong>
          </div>
          <div className="miniStat">
            <span>Uploads</span>
            <strong>{visibleDocumentCount}</strong>
          </div>
          <div className="miniStat">
            <span>Requests</span>
            <strong>{requests.length}</strong>
          </div>
        </div>
      </section>
    </div>
  );
}
