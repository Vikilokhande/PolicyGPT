import { CheckCircle2, HelpCircle, Send } from "lucide-react";
import { useState } from "react";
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
    <div style={{ maxWidth: 900, margin: "0 auto", padding: 24 }}>
      <h2 style={{ margin: "0 0 4px", fontSize: 20, fontWeight: 600, color: "#ececf1" }}>
        HR Requests
      </h2>
      <p style={{ margin: "0 0 20px", fontSize: 14, color: "#8e8ea0" }}>
        Submit questions or requests to the HR team.
      </p>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1.5fr", gap: 20, alignItems: "start" }}>
        {/* Submit form */}
        <div style={{
          padding: 20, borderRadius: 12,
          background: "rgba(255,255,255,0.03)",
          border: "1px solid rgba(255,255,255,0.06)",
        }}>
          <h3 style={{ margin: "0 0 16px", fontSize: 15, fontWeight: 600, color: "#ececf1" }}>
            New Request
          </h3>
          <form
            onSubmit={(event) => {
              event.preventDefault();
              if (!form.subject.trim() || !form.details.trim()) return;
              onSubmitRequest(form);
              setForm({ type: requestOptions[0], subject: "", details: "" });
            }}
            style={{ display: "flex", flexDirection: "column", gap: 10 }}
          >
            <select
              value={form.type}
              onChange={(e) => setForm((c) => ({ ...c, type: e.target.value }))}
              style={{
                padding: "10px 12px", borderRadius: 8, fontSize: 14,
                border: "1px solid rgba(255,255,255,0.08)",
                background: "rgba(255,255,255,0.04)", color: "#ececf1",
                outline: "none",
              }}
            >
              {requestOptions.map((opt) => <option key={opt} value={opt}>{opt}</option>)}
            </select>
            <input
              placeholder="Subject"
              value={form.subject}
              onChange={(e) => setForm((c) => ({ ...c, subject: e.target.value }))}
              style={{
                padding: "10px 12px", borderRadius: 8, fontSize: 14,
                border: "1px solid rgba(255,255,255,0.08)",
                background: "rgba(255,255,255,0.04)", color: "#ececf1",
                outline: "none",
              }}
            />
            <textarea
              placeholder="Describe your request..."
              value={form.details}
              onChange={(e) => setForm((c) => ({ ...c, details: e.target.value }))}
              rows={3}
              style={{
                padding: "10px 12px", borderRadius: 8, fontSize: 14,
                border: "1px solid rgba(255,255,255,0.08)",
                background: "rgba(255,255,255,0.04)", color: "#ececf1",
                resize: "vertical", outline: "none",
                fontFamily: "inherit",
              }}
            />
            <button
              type="submit"
              style={{
                display: "flex", alignItems: "center", justifyContent: "center",
                gap: 8, padding: "10px 16px", borderRadius: 8,
                border: "none", fontSize: 14, fontWeight: 600,
                background: "#ececf1", color: "#0f1117",
                cursor: "pointer",
              }}
            >
              <Send size={14} />
              Submit
            </button>
          </form>
        </div>

        {/* Request list */}
        <div>
          <div style={{
            display: "grid", gridTemplateColumns: "1fr auto",
            padding: "10px 14px", fontSize: 12, fontWeight: 600,
            color: "#6b6b7b", textTransform: "uppercase", letterSpacing: "0.05em",
            borderBottom: "1px solid rgba(255,255,255,0.06)",
          }}>
            <span>Subject</span>
            <span>Status</span>
          </div>

          {requests.length === 0 ? (
            <div style={{ padding: "40px 20px", textAlign: "center", color: "#6b6b7b", fontSize: 14 }}>
              No requests yet. Your HR questions will appear here once you submit one.
            </div>
          ) : (
            <div style={{ display: "flex", flexDirection: "column" }}>
              {requests.map((request) => (
                <div
                  key={request.id}
                  style={{
                    display: "grid", gridTemplateColumns: "1fr auto",
                    alignItems: "center", gap: 12,
                    padding: "12px 14px",
                    borderBottom: "1px solid rgba(255,255,255,0.04)",
                  }}
                >
                  <div style={{ minWidth: 0 }}>
                    <div style={{
                      display: "flex", alignItems: "center", gap: 8,
                    }}>
                      {request.status === "resolved"
                        ? <CheckCircle2 size={14} style={{ color: "#34d399", flexShrink: 0 }} />
                        : <HelpCircle size={14} style={{ color: "#8e8ea0", flexShrink: 0 }} />
                      }
                      <span style={{
                        fontSize: 14, fontWeight: 500, color: "#ececf1",
                        overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap",
                      }}>
                        {request.subject}
                      </span>
                    </div>
                    <div style={{ fontSize: 12, color: "#6b6b7b", marginTop: 2, marginLeft: 22 }}>
                      {request.type} · {new Date(request.createdAt).toLocaleDateString()}
                    </div>
                  </div>
                  <StatusBadge status={request.status === "resolved" ? "embedded" : "processing"}>
                    {request.status}
                  </StatusBadge>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
