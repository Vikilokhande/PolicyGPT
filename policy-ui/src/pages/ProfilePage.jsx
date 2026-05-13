import { Mail, Phone, ShieldUser, User, Hash } from "lucide-react";

function ProfileField({ icon: Icon, label, value }) {
  return (
    <div
      style={{
        display: "flex",
        alignItems: "center",
        gap: 12,
        padding: "12px 16px",
        borderRadius: 10,
        background: "rgba(255,255,255,0.03)",
        border: "1px solid rgba(255,255,255,0.06)",
      }}
    >
      <div style={{
        width: 32, height: 32, borderRadius: 8,
        background: "rgba(255,255,255,0.04)",
        display: "grid", placeItems: "center",
        color: "#8e8ea0", flexShrink: 0,
      }}>
        <Icon size={15} />
      </div>
      <div style={{ flex: 1, minWidth: 0 }}>
        <div style={{ fontSize: 11, color: "#6b6b7b", fontWeight: 500, textTransform: "uppercase", letterSpacing: "0.05em" }}>
          {label}
        </div>
        <div style={{ fontSize: 14, color: "#ececf1", fontWeight: 500, marginTop: 2 }}>
          {value || "—"}
        </div>
      </div>
    </div>
  );
}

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
    <div style={{ maxWidth: 560, margin: "0 auto", padding: 24 }}>
      {/* Avatar + Name */}
      <div style={{
        display: "flex", flexDirection: "column", alignItems: "center",
        gap: 12, padding: "32px 0 24px", textAlign: "center",
      }}>
        <div style={{
          width: 72, height: 72, borderRadius: 20,
          background: "rgba(255,255,255,0.06)",
          border: "1px solid rgba(255,255,255,0.08)",
          display: "grid", placeItems: "center",
          fontSize: 28, fontWeight: 600, color: "#ececf1",
        }}>
          {(user?.name || user?.username || "U").charAt(0).toUpperCase()}
        </div>
        <div>
          <h2 style={{ margin: 0, fontSize: 20, fontWeight: 600, color: "#ececf1" }}>
            {user?.name || user?.username || "User"}
          </h2>
          <p style={{ margin: "4px 0 0", fontSize: 13, color: "#8e8ea0" }}>
            {user?.email || "No email"}
          </p>
        </div>
      </div>

      {/* Labeled fields */}
      <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
        <ProfileField icon={Hash} label="Employee ID" value={user?.employee_id} />
        <ProfileField icon={User} label="Full Name" value={user?.name || user?.username} />
        <ProfileField icon={Mail} label="Email" value={user?.email} />
        <ProfileField icon={Phone} label="Phone" value={user?.phone} />
        <ProfileField icon={ShieldUser} label="Role" value={user?.role} />
      </div>

      {/* Stats */}
      <div style={{
        display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 8,
        marginTop: 16,
      }}>
        {[
          { label: "Queries", value: queryCount },
          { label: "Uploads", value: visibleDocumentCount },
          { label: "Requests", value: requests.length },
        ].map(({ label, value }) => (
          <div key={label} style={{
            padding: "16px 12px", borderRadius: 10, textAlign: "center",
            background: "rgba(255,255,255,0.03)", border: "1px solid rgba(255,255,255,0.06)",
          }}>
            <div style={{ fontSize: 11, color: "#6b6b7b", fontWeight: 500, textTransform: "uppercase", letterSpacing: "0.05em" }}>
              {label}
            </div>
            <div style={{ fontSize: 22, fontWeight: 600, color: "#ececf1", marginTop: 4 }}>
              {value}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
