import { useNavigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext";
import ChatHistory from "./ChatHistory";

function getDashboardPath(role) {
  return role === "management" ? "/management" : "/employee";
}

export default function Sidebar({
  sessions,
  activeSessionId,
  searchTerm,
  onSearchChange,
  onNewChat,
  onSelectSession,
  onRenameSession,
  onDeleteSession,
}) {
  const { user, logout } = useAuth();
  const navigate = useNavigate();
  const canAccessManagement = user?.role === "management";

  return (
    <aside className="dashboardSidebar cardPanel">
      <div className="sidebarBrand">
        <div className="brandBadge">PG</div>
        <div>
          <strong>PolicyGPT</strong>
          <p>Policy workspace</p>
        </div>
      </div>

      <button type="button" className="primarySidebarButton" onClick={onNewChat}>
        New Chat
      </button>

      <div className="sidebarNav">
        <button
          type="button"
          className="navButton"
          onClick={() => navigate(getDashboardPath(user?.role))}
        >
          Dashboard
        </button>
        <button
          type="button"
          className="navButton"
          onClick={() => canAccessManagement && navigate("/management")}
          disabled={!canAccessManagement}
        >
          Management
        </button>
      </div>

      <ChatHistory
        sessions={sessions}
        activeSessionId={activeSessionId}
        searchTerm={searchTerm}
        onSearchChange={onSearchChange}
        onSelectSession={onSelectSession}
        onRenameSession={onRenameSession}
        onDeleteSession={onDeleteSession}
      />

      <div className="sidebarFooter">
        <div className="userCard">
          <span className="userRole">{user?.role || "employee"}</span>
          <strong>{user?.name || user?.username}</strong>
          <small>{user?.username}</small>
        </div>
        <button
          type="button"
          className="navButton navButtonDanger"
          onClick={() => {
            logout();
            navigate("/login", { replace: true });
          }}
        >
          Logout
        </button>
      </div>
    </aside>
  );
}
