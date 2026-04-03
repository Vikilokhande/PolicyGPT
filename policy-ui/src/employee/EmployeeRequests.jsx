import { CheckCircle2, HelpCircle, Send, Sparkles } from "lucide-react";
import { useState } from "react";
import GlassCard from "../cards/GlassCard";
import StatusBadge from "../ui/StatusBadge";

const requestOptions = [
  "Leave Info",
  "Policy Clarification",
  "HR Request",
];

export default function EmployeeRequests({
  requests,
  onSubmitRequest,
}) {
  const [form, setForm] = useState({
    type: requestOptions[0],
    subject: "",
    details: "",
  });

  return (
    <div className="portalSplitLayout">
      <GlassCard
        eyebrow="Employee services"
        title="Submit a request"
        description="Route policy questions and HR requests to the right team."
      >
        <form
          className="requestForm"
          onSubmit={(event) => {
            event.preventDefault();
            if (!form.subject.trim() || !form.details.trim()) {
              return;
            }

            onSubmitRequest(form);
            setForm({
              type: requestOptions[0],
              subject: "",
              details: "",
            });
          }}
        >
          <select
            className="docktalkInput"
            value={form.type}
            onChange={(event) => setForm((current) => ({ ...current, type: event.target.value }))}
          >
            {requestOptions.map((option) => (
              <option key={option} value={option}>
                {option}
              </option>
            ))}
          </select>
          <input
            className="docktalkInput"
            placeholder="Request subject"
            value={form.subject}
            onChange={(event) => setForm((current) => ({ ...current, subject: event.target.value }))}
          />
          <textarea
            className="docktalkTextarea"
            placeholder="Describe what you need from HR or policy support"
            value={form.details}
            onChange={(event) => setForm((current) => ({ ...current, details: event.target.value }))}
          />
          <button type="submit" className="primaryActionButton">
            <Send size={16} />
            Submit request
          </button>
        </form>
      </GlassCard>

      <GlassCard
        eyebrow="Request queue"
        title="My requests"
        description="Track open and resolved items without changing backend workflows."
      >
        <div className="requestList">
          {requests.map((request) => (
            <div key={request.id} className="requestItem">
              <div className="requestItemIcon">
                {request.status === "resolved" ? <CheckCircle2 size={18} /> : <HelpCircle size={18} />}
              </div>
              <div className="requestItemCopy">
                <strong>{request.subject}</strong>
                <p>{request.details}</p>
                <div className="requestItemMeta">
                  <StatusBadge status={request.status === "resolved" ? "embedded" : "processing"}>
                    {request.status}
                  </StatusBadge>
                  <span>{request.type}</span>
                  <span>{new Date(request.createdAt).toLocaleDateString()}</span>
                </div>
              </div>
            </div>
          ))}

          {!requests.length ? (
            <div className="emptyIllustration">
              <Sparkles size={18} />
              <span>No employee requests yet.</span>
            </div>
          ) : null}
        </div>
      </GlassCard>
    </div>
  );
}
