import ChartCard from "../analytics/ChartCard";

export default function UserAnalytics({ users, userActivity }) {
  return (
    <div className="pageStack">
      <ChartCard title="User activity" subtitle="Employees most active in the local workspace">
        <div className="listPanel">
          {users.length ? (
            users.map((user) => (
              <div key={user.id} className="requestRow">
                <div>
                  <strong>{user.name}</strong>
                  <p>
                    {user.queries} queries, {user.documents} documents, {user.requests} requests
                  </p>
                </div>
                <div className="requestMeta">
                  <span className="pill">
                    {user.lastActivity
                      ? new Date(user.lastActivity).toLocaleDateString()
                      : "No activity"}
                  </span>
                </div>
              </div>
            ))
          ) : (
            <div className="emptyStateCard">
              <strong>No user activity yet</strong>
              <span>Analytics will fill in as people chat and upload documents.</span>
            </div>
          )}
        </div>
      </ChartCard>

      <ChartCard title="Top contributors" subtitle="Users with the most activity">
        <div className="rankList">
          {userActivity.map((item) => (
            <div key={item.label} className="rankItem">
              <strong>{item.label}</strong>
              <span>{item.value} actions</span>
            </div>
          ))}
        </div>
      </ChartCard>
    </div>
  );
}
