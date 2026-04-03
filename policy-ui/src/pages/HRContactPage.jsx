import { useState } from "react";

export default function HRContactPage({ requests, onSubmitRequest }) {
  const [form, setForm] = useState({
    subject: "",
    description: "",
  });

  return (
    <div className="compactCenterPage">
      <section className="glassPanel formPanelCompact">
        <div className="sectionHeading sectionHeadingCompact">
          <div>
            <h3>Contact HR</h3>
            <p>Quick help request for HR support.</p>
          </div>
        </div>

        <div className="formStack">
          <input
            className="fieldInput"
            placeholder="Subject"
            value={form.subject}
            onChange={(event) => setForm((current) => ({ ...current, subject: event.target.value }))}
          />
          <textarea
            className="fieldTextarea"
            placeholder="Message"
            value={form.description}
            onChange={(event) => setForm((current) => ({ ...current, description: event.target.value }))}
          />
          <button
            type="button"
            className="primaryButton"
            onClick={() => {
              if (!form.subject.trim() || !form.description.trim()) {
                return;
              }

              onSubmitRequest(form);
              setForm({
                subject: "",
                description: "",
              });
            }}
          >
            Submit request
          </button>
        </div>

        <div className="inlineList">
          <div>
            <h4 className="compactTitle">Recent requests</h4>
          </div>
          {requests.slice(0, 3).length ? (
            requests.slice(0, 4).map((request) => (
              <div key={request.id} className="requestRow">
                <div>
                  <strong>{request.subject}</strong>
                  <p>{request.description}</p>
                </div>
                <div className="requestMeta">
                  <span className="pill">{request.status.replace("_", " ")}</span>
                </div>
              </div>
            ))
          ) : (
            <div className="emptyStateCard">
              <strong>No requests yet</strong>
              <span>Submit your first HR request from the form above.</span>
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
