import { Link } from "react-router-dom";

export default function EmployeeRequestsPage({ requests }) {
  return (
    <div className="compactCenterPage">
      <div
        className="sectionHeading sectionHeadingCompact"
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          gap: 16,
          flexWrap: "wrap",
        }}
      >
        <div>
          <h3>My requests</h3>
          <p>Simple request table.</p>
        </div>

        <Link
          to="/employee/hr-contact"
          className="primaryButton"
          style={{ textDecoration: "none" }}
        >
          Contact HR
        </Link>
      </div>

      <div className="tablePanel">
        <div className="tableHeader">
          <span>Subject</span>
          <span>Status</span>
        </div>
        {requests.length ? (
          requests.map((request) => (
            <div key={request.id} className="tableRow">
              <div>
                <strong>{request.subject}</strong>
                <p>{request.description}</p>
              </div>
              <div className="requestMeta requestMetaCompact">
                <span className="pill">{request.status.replace("_", " ")}</span>
              </div>
            </div>
          ))
        ) : (
          <div className="emptyStateCard">
            <strong>No requests yet</strong>
            <span>Your HR questions will appear here once you submit one.</span>
          </div>
        )}
      </div>
    </div>
  );
}
