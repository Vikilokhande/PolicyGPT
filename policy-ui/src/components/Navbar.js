import { useNavigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext";

function getDashboardPath(role) {
  return role === "management" ? "/management" : "/employee";
}

export default function Navbar({ title, subtitle, onNewChat }) {
  const { user, logout } = useAuth();
  const navigate = useNavigate();

  const handleLogout = () => {
    logout();
    navigate("/login", { replace: true });
  };

  return (
    <header className="topbar">
      <div>
        <p className="topbarEyebrow">{user?.role || "employee"} workspace</p>
        <h1>{title}</h1>
        {subtitle ? <p className="topbarSubtitle">{subtitle}</p> : null}
      </div>

      <div className="topbarActions">
        <button
          type="button"
          className="secondaryButton"
          onClick={() => navigate(getDashboardPath(user?.role))}
        >
          Dashboard
        </button>
        {onNewChat ? (
          <button type="button" className="secondaryButton" onClick={onNewChat}>
            New Chat
          </button>
        ) : null}
        <div className="userPill">
          <span>{user?.name || user?.username}</span>
          <strong>{user?.username}</strong>
        </div>
        <button type="button" className="dangerButton" onClick={handleLogout}>
          Logout
        </button>
      </div>
    </header>
  );
}
