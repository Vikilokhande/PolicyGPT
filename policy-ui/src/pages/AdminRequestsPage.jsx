export default function AdminRequestsPage({ requests, onUpdateStatus }) {
  return (
    <div className="pageStack">
      <div className="sectionHeading">
        <div>
          <h3>HR requests</h3>
          <p>Manage open requests and keep employees informed.</p>
        </div>
      </div>

      <div className="listPanel">
        {requests.length ? (
          requests.map((request) => (
            <div key={request.id} className="requestRow">
              <div>
                <strong>{request.subject}</strong>
                <p>
                  {request.requesterName} • {request.description}
                </p>
              </div>
              <div className="buttonRow">
                {[
                  { id: "open", label: "Open" },
                  { id: "in_progress", label: "In progress" },
                  { id: "closed", label: "Closed" },
                ].map((status) => (
                  <button
                    key={status.id}
                    type="button"
                    className={`pillButton ${request.status === status.id ? "pillButtonActive" : ""}`}
                    onClick={() => onUpdateStatus(request.id, status.id)}
                  >
                    {status.label}
                  </button>
                ))}
              </div>
            </div>
          ))
        ) : (
          <div className="emptyStateCard">
            <strong>No HR requests</strong>
            <span>Employee support requests will appear here as they are submitted.</span>
          </div>
        )}
      </div>
    </div>
  );
}
