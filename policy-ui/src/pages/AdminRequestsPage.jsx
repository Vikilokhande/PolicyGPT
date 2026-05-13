import { useCallback, useEffect, useState } from "react";
import { MessageSquare, Send, ChevronDown, ChevronUp } from "lucide-react";
import { fetchAllRequests, replyToHrRequest, updateHrRequestStatus } from "../services/hrService";

function formatDate(value) {
  if (!value) return "";
  return new Date(value).toLocaleString([], {
    month: "short", day: "numeric", hour: "numeric", minute: "2-digit",
  });
}

function StatusPills({ currentStatus, onUpdateStatus, disabled }) {
  const statuses = [
    { id: "open", label: "Open" },
    { id: "in_progress", label: "In Progress" },
    { id: "closed", label: "Closed" },
  ];

  return (
    <div style={{ display: "flex", gap: 4 }}>
      {statuses.map((status) => (
        <button
          key={status.id}
          type="button"
          disabled={disabled}
          onClick={() => onUpdateStatus(status.id)}
          style={{
            padding: "5px 12px", borderRadius: 999,
            fontSize: 12, fontWeight: 500, cursor: disabled ? "not-allowed" : "pointer",
            border: "1px solid",
            borderColor: currentStatus === status.id ? "rgba(255,255,255,0.12)" : "rgba(255,255,255,0.06)",
            background: currentStatus === status.id ? "rgba(255,255,255,0.08)" : "transparent",
            color: currentStatus === status.id ? "#ececf1" : "#8e8ea0",
            transition: "all 0.12s",
            opacity: disabled ? 0.5 : 1,
          }}
        >
          {status.label}
        </button>
      ))}
    </div>
  );
}

function ReplyThread({ replies }) {
  if (!replies || replies.length === 0) return null;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 8, marginTop: 10 }}>
      {replies.map((reply) => {
        const isHr = reply.userRole === "hr" || reply.userRole === "admin";
        return (
          <div
            key={reply.id}
            style={{
              display: "flex", gap: 10, alignItems: "flex-start",
              padding: "10px 14px", borderRadius: 10,
              background: isHr ? "rgba(79,140,255,0.06)" : "rgba(255,255,255,0.03)",
              border: `1px solid ${isHr ? "rgba(79,140,255,0.14)" : "rgba(255,255,255,0.05)"}`,
            }}
          >
            <div
              style={{
                width: 28, height: 28, borderRadius: 8, flexShrink: 0,
                background: isHr
                  ? "linear-gradient(135deg, #4f8cff, #38bdf8)"
                  : "rgba(255,255,255,0.08)",
                display: "grid", placeItems: "center",
                fontSize: 11, fontWeight: 700, color: "#fff",
              }}
            >
              {(reply.userName || "U").charAt(0).toUpperCase()}
            </div>
            <div style={{ flex: 1, minWidth: 0 }}>
              <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <span style={{ fontSize: 13, fontWeight: 600, color: "#ececf1" }}>
                  {reply.userName || "User"}
                </span>
                <span style={{
                  fontSize: 10, fontWeight: 600, padding: "2px 6px", borderRadius: 999,
                  background: isHr ? "rgba(79,140,255,0.15)" : "rgba(148,163,184,0.12)",
                  color: isHr ? "#60a5fa" : "#94a3b8",
                  textTransform: "uppercase", letterSpacing: "0.04em",
                }}>
                  {reply.userRole}
                </span>
                <span style={{ fontSize: 11, color: "#6b6b7b" }}>
                  {formatDate(reply.createdAt)}
                </span>
              </div>
              <p style={{ margin: "4px 0 0", fontSize: 13, color: "#d1d5db", lineHeight: 1.5 }}>
                {reply.message}
              </p>
            </div>
          </div>
        );
      })}
    </div>
  );
}

function ReplyInput({ onSubmit, disabled }) {
  const [message, setMessage] = useState("");
  const [sending, setSending] = useState(false);

  const handleSend = async () => {
    if (!message.trim() || sending || disabled) return;
    setSending(true);
    try {
      await onSubmit(message.trim());
      setMessage("");
    } finally {
      setSending(false);
    }
  };

  return (
    <div style={{
      display: "flex", gap: 8, marginTop: 8,
      padding: "8px 10px", borderRadius: 10,
      background: "rgba(255,255,255,0.02)",
      border: "1px solid rgba(255,255,255,0.06)",
    }}>
      <input
        value={message}
        onChange={(e) => setMessage(e.target.value)}
        onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); handleSend(); } }}
        placeholder="Type a reply..."
        disabled={sending || disabled}
        style={{
          flex: 1, background: "transparent", border: "none", outline: "none",
          color: "#ececf1", fontSize: 13, fontFamily: "inherit",
        }}
      />
      <button
        type="button"
        onClick={handleSend}
        disabled={!message.trim() || sending || disabled}
        style={{
          width: 32, height: 32, borderRadius: 8, border: "none",
          background: message.trim() ? "linear-gradient(135deg, #4f8cff, #38bdf8)" : "rgba(255,255,255,0.06)",
          color: message.trim() ? "#fff" : "#4a4a5a",
          display: "grid", placeItems: "center",
          cursor: message.trim() && !sending ? "pointer" : "default",
          transition: "all 0.15s",
        }}
      >
        <Send size={13} />
      </button>
    </div>
  );
}

export default function AdminRequestsPage({ token, onUpdateStatus: _legacyOnUpdateStatus }) {
  const [requests, setRequests] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [expandedIds, setExpandedIds] = useState(new Set());
  const [busyIds, setBusyIds] = useState(new Set());

  const loadRequests = useCallback(async () => {
    if (!token) return;
    setLoading(true);
    setError("");
    try {
      const data = await fetchAllRequests(token);
      setRequests(data);
    } catch (err) {
      setError(err?.message || "Unable to load requests.");
    } finally {
      setLoading(false);
    }
  }, [token]);

  useEffect(() => { loadRequests(); }, [loadRequests]);

  const toggleExpanded = (id) => {
    setExpandedIds((prev) => {
      const next = new Set(prev);
      next.has(id) ? next.delete(id) : next.add(id);
      return next;
    });
  };

  const handleStatusChange = async (requestId, status) => {
    if (!token) return;
    setBusyIds((prev) => new Set(prev).add(requestId));
    try {
      await updateHrRequestStatus(requestId, status, token);
      await loadRequests();
    } catch { /* toast would go here */ }
    finally {
      setBusyIds((prev) => { const n = new Set(prev); n.delete(requestId); return n; });
    }
  };

  const handleReply = async (requestId, message) => {
    if (!token) return;
    await replyToHrRequest(requestId, message, token);
    await loadRequests();
    // Auto-expand to see the new reply
    setExpandedIds((prev) => new Set(prev).add(requestId));
  };

  if (loading) {
    return (
      <div style={{ maxWidth: 900, margin: "0 auto", padding: 24 }}>
        <div style={{ color: "#8e8ea0", fontSize: 14, textAlign: "center", padding: 40 }}>
          Loading requests...
        </div>
      </div>
    );
  }

  return (
    <div style={{ maxWidth: 900, margin: "0 auto", padding: 24 }}>
      <h2 style={{ margin: "0 0 4px", fontSize: 20, fontWeight: 600, color: "#ececf1" }}>
        HR Requests
      </h2>
      <p style={{ margin: "0 0 20px", fontSize: 14, color: "#8e8ea0" }}>
        Manage open requests, reply to employees, and track status.
      </p>

      {error && (
        <div style={{ color: "#f87171", fontSize: 13, marginBottom: 16, padding: "10px 14px", borderRadius: 8, background: "rgba(248,113,113,0.08)", border: "1px solid rgba(248,113,113,0.18)" }}>
          {error}
        </div>
      )}

      <div style={{
        borderRadius: 12,
        border: "1px solid rgba(255,255,255,0.06)",
        overflow: "hidden",
      }}>
        {requests.length > 0 ? (
          requests.map((request) => {
            const isExpanded = expandedIds.has(request.id);
            const isBusy = busyIds.has(request.id);
            const replyCount = request.replies?.length || 0;

            return (
              <div
                key={request.id}
                style={{
                  borderBottom: "1px solid rgba(255,255,255,0.04)",
                }}
              >
                {/* Request header row */}
                <div style={{
                  display: "flex", alignItems: "center", gap: 12,
                  padding: "14px 16px",
                }}>
                  <div style={{ flex: 1, minWidth: 0 }}>
                    <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                      <span style={{ fontSize: 14, fontWeight: 500, color: "#ececf1" }}>
                        {request.subject}
                      </span>
                      {request.priority && request.priority !== "medium" && (
                        <span style={{
                          fontSize: 10, fontWeight: 600, padding: "2px 6px", borderRadius: 999,
                          background: request.priority === "high" ? "rgba(248,113,113,0.12)" : "rgba(148,163,184,0.12)",
                          color: request.priority === "high" ? "#f87171" : "#94a3b8",
                          textTransform: "uppercase",
                        }}>
                          {request.priority}
                        </span>
                      )}
                    </div>
                    <div style={{ fontSize: 13, color: "#6b6b7b", marginTop: 2 }}>
                      {request.requesterName} · {request.description || "No description"}
                    </div>
                    <div style={{ fontSize: 11, color: "#4a4a5a", marginTop: 2 }}>
                      {formatDate(request.createdAt)}
                    </div>
                  </div>

                  <StatusPills
                    currentStatus={request.status}
                    onUpdateStatus={(status) => handleStatusChange(request.id, status)}
                    disabled={isBusy}
                  />

                  {/* Expand/collapse thread */}
                  <button
                    type="button"
                    onClick={() => toggleExpanded(request.id)}
                    style={{
                      display: "flex", alignItems: "center", gap: 4,
                      padding: "5px 10px", borderRadius: 8,
                      border: "1px solid rgba(255,255,255,0.06)",
                      background: isExpanded ? "rgba(79,140,255,0.08)" : "rgba(255,255,255,0.03)",
                      color: isExpanded ? "#60a5fa" : "#8e8ea0",
                      fontSize: 12, fontWeight: 500, cursor: "pointer",
                      transition: "all 0.12s",
                    }}
                  >
                    <MessageSquare size={12} />
                    {replyCount}
                    {isExpanded ? <ChevronUp size={12} /> : <ChevronDown size={12} />}
                  </button>
                </div>

                {/* Expanded thread */}
                {isExpanded && (
                  <div style={{
                    padding: "0 16px 14px",
                    borderTop: "1px solid rgba(255,255,255,0.03)",
                  }}>
                    <ReplyThread replies={request.replies} />
                    <ReplyInput
                      onSubmit={(msg) => handleReply(request.id, msg)}
                      disabled={isBusy}
                    />
                  </div>
                )}
              </div>
            );
          })
        ) : (
          <div style={{ padding: "40px 20px", textAlign: "center" }}>
            <div style={{ fontSize: 14, fontWeight: 500, color: "#ececf1", marginBottom: 4 }}>
              No HR requests
            </div>
            <div style={{ fontSize: 13, color: "#6b6b7b" }}>
              Employee support requests will appear here as they are submitted.
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
