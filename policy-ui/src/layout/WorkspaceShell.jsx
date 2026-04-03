import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import Header from "./Header";
import Sidebar from "./Sidebar";
import { useAuth } from "../context/AuthContext";

const SIDEBAR_KEY = "docktalk-sidebar-collapsed";

export default function WorkspaceShell({
  appName,
  workspaceName,
  navItems,
  headerTitle,
  searchValue,
  onSearchChange,
  searchPlaceholder,
  statusLabel,
  user,
  children,
  secondaryAction,
  footerNote,
  history,
  profileMenuItems,
}) {
  const navigate = useNavigate();
  const { logout } = useAuth();
  const [collapsed, setCollapsed] = useState(() => localStorage.getItem(SIDEBAR_KEY) === "true");

  useEffect(() => {
    localStorage.setItem(SIDEBAR_KEY, String(collapsed));
  }, [collapsed]);

  return (
    <div className={`workspaceShell ${collapsed ? "workspaceShellCollapsed" : ""}`}>
      <Sidebar
        appName={appName}
        workspaceName={workspaceName}
        navItems={navItems}
        user={user}
        footerNote={footerNote}
        collapsed={collapsed}
        onToggleCollapsed={() => setCollapsed((current) => !current)}
        history={history}
      />

      <div className="workspaceMain">
        <Header
          title={headerTitle}
          statusLabel={statusLabel}
          searchValue={searchValue}
          onSearchChange={onSearchChange}
          searchPlaceholder={searchPlaceholder}
          user={user}
          secondaryAction={secondaryAction}
          profileMenuItems={profileMenuItems}
          onLogout={() => {
            logout();
            navigate("/login", { replace: true });
          }}
        />
        <main className="workspaceContent">{children}</main>
      </div>
    </div>
  );
}
