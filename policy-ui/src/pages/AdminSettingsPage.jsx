export default function AdminSettingsPage({ snapshot }) {
  return (
    <div className="pageStack pageStackNarrow">
      <section className="glassPanel">
        <div className="sectionHeading">
          <div>
            <h3>System status</h3>
            <p>Frontend-only overview with the backend workflow left unchanged.</p>
          </div>
        </div>

        <div className="listPanel">
          <div className="requestRow">
            <div>
              <strong>Analytics source</strong>
              <p>Local workspace activity, persisted chat sessions, and HR request records.</p>
            </div>
            <div className="requestMeta">
              <span className="pill">Healthy</span>
            </div>
          </div>
          <div className="requestRow">
            <div>
              <strong>Tracked users</strong>
              <p>{snapshot.users.length} active profiles in this browser workspace.</p>
            </div>
            <div className="requestMeta">
              <span className="pill">Live</span>
            </div>
          </div>
          <div className="requestRow">
            <div>
              <strong>Tracked documents</strong>
              <p>{snapshot.documents.length} indexed references surfaced in the UI.</p>
            </div>
            <div className="requestMeta">
              <span className="pill">Synced</span>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
