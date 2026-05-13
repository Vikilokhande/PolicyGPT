import { useState } from "react";
import { Send } from "lucide-react";

export default function HRContactPage({ requests, onSubmitRequest }) {
  const [form, setForm] = useState({
    subject: "",
    description: "",
  });
  const [submitting, setSubmitting] = useState(false);

  const inputStyle = {
    padding: "10px 14px", borderRadius: 8, fontSize: 14,
    border: "1px solid rgba(255,255,255,0.08)",
    background: "rgba(255,255,255,0.04)", color: "#ececf1",
    outline: "none", fontFamily: "inherit",
  };

  async function handleSubmit() {
    if (!form.subject.trim() || !form.description.trim() || submitting) return;
    setSubmitting(true);
    try {
      await onSubmitRequest(form);
      setForm({ subject: "", description: "" });
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div style={{ maxWidth: 560, margin: "0 auto", padding: 24 }}>
      <h2 style={{ margin: "0 0 4px", fontSize: 20, fontWeight: 600, color: "#ececf1" }}>
        Contact HR
      </h2>
      <p style={{ margin: "0 0 24px", fontSize: 14, color: "#8e8ea0" }}>
        Submit a question or request to the HR team.
      </p>

      {/* Form */}
      <div style={{
        display: "flex", flexDirection: "column", gap: 12,
        padding: 20, borderRadius: 12,
        background: "rgba(255,255,255,0.03)",
        border: "1px solid rgba(255,255,255,0.06)",
        marginBottom: 24,
      }}>
        <div>
          <label style={{ display: "block", fontSize: 12, fontWeight: 500, color: "#8e8ea0", marginBottom: 6, textTransform: "uppercase", letterSpacing: "0.04em" }}>
            Subject
          </label>
          <input
            placeholder="What do you need help with?"
            value={form.subject}
            onChange={(e) => setForm((c) => ({ ...c, subject: e.target.value }))}
            style={{ ...inputStyle, width: "100%" }}
            disabled={submitting}
          />
        </div>
        <div>
          <label style={{ display: "block", fontSize: 12, fontWeight: 500, color: "#8e8ea0", marginBottom: 6, textTransform: "uppercase", letterSpacing: "0.04em" }}>
            Message
          </label>
          <textarea
            placeholder="Describe your request in detail..."
            value={form.description}
            onChange={(e) => setForm((c) => ({ ...c, description: e.target.value }))}
            rows={4}
            style={{ ...inputStyle, width: "100%", resize: "vertical" }}
            disabled={submitting}
          />
        </div>
        <button
          type="button"
          onClick={handleSubmit}
          disabled={!form.subject.trim() || !form.description.trim() || submitting}
          style={{
            display: "flex", alignItems: "center", justifyContent: "center",
            gap: 8, padding: "10px 16px", borderRadius: 8,
            border: "none", fontSize: 14, fontWeight: 600,
            background: "#ececf1", color: "#0f1117",
            cursor: submitting ? "not-allowed" : "pointer",
            alignSelf: "flex-start",
            opacity: submitting ? 0.6 : 1,
          }}
        >
          <Send size={14} />
          {submitting ? "Submitting..." : "Submit Request"}
        </button>
      </div>

      {/* Recent requests */}
      <h3 style={{ margin: "0 0 12px", fontSize: 15, fontWeight: 600, color: "#ececf1" }}>
        Recent Requests
      </h3>
      {requests.slice(0, 4).length > 0 ? (
        <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
          {requests.slice(0, 4).map((request) => (
            <div
              key={request.id}
              style={{
                display: "flex", justifyContent: "space-between", alignItems: "center",
                padding: "12px 16px", borderRadius: 10,
                background: "rgba(255,255,255,0.03)",
                border: "1px solid rgba(255,255,255,0.06)",
              }}
            >
              <div style={{ minWidth: 0, flex: 1 }}>
                <div style={{ fontSize: 14, fontWeight: 500, color: "#ececf1" }}>
                  {request.subject}
                </div>
                <div style={{ fontSize: 13, color: "#6b6b7b", marginTop: 2 }}>
                  {request.description}
                </div>
                {request.replies?.length > 0 && (
                  <div style={{ fontSize: 11, color: "#60a5fa", marginTop: 4 }}>
                    {request.replies.length} {request.replies.length === 1 ? "reply" : "replies"}
                  </div>
                )}
              </div>
              <span style={{
                padding: "4px 10px", borderRadius: 999, fontSize: 12, fontWeight: 500,
                background: request.status === "closed" ? "rgba(52,211,153,0.12)" : "rgba(251,191,36,0.12)",
                color: request.status === "closed" ? "#34d399" : "#fbbf24",
                flexShrink: 0, marginLeft: 12,
              }}>
                {request.status.replace("_", " ")}
              </span>
            </div>
          ))}
        </div>
      ) : (
        <div style={{
          padding: "32px 20px", textAlign: "center",
          borderRadius: 12, border: "1px solid rgba(255,255,255,0.06)",
        }}>
          <div style={{ fontSize: 14, fontWeight: 500, color: "#ececf1", marginBottom: 4 }}>
            No requests yet
          </div>
          <div style={{ fontSize: 13, color: "#6b6b7b" }}>
            Submit your first HR request using the form above.
          </div>
        </div>
      )}
    </div>
  );
}
