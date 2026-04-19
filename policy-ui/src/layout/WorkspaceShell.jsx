import { useEffect, useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import Header from "./Header";
import WorkspaceSidebar from "./WorkspaceSidebar";
import { useAuth } from "../context/AuthContext";

const SIDEBAR_KEY = "docktalk-sidebar-collapsed";

export default function WorkspaceShell({
  appName,
  workspaceName,
  sidebarSections,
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
  accountItems,
  profileMenuItems,
}) {
  const location = useLocation();
  const navigate = useNavigate();
  const { logout } = useAuth();
  const [collapsed, setCollapsed] = useState(() => localStorage.getItem(SIDEBAR_KEY) === "true");
  const isChatRoute = /\/(chat|assistant)(\/|$)/.test(location.pathname);

  useEffect(() => {
    localStorage.setItem(SIDEBAR_KEY, String(collapsed));
  }, [collapsed]);

  return (
    <div
      className={`workspaceShell ${collapsed ? "workspaceShellCollapsed" : ""}`}
      style={{
        display: "flex",
        minHeight: 0,
        height: "100vh",
        overflow: "hidden",
      }}
    >
      <WorkspaceSidebar
        appName={appName}
        workspaceName={workspaceName}
        sections={sidebarSections}
        accountItems={accountItems}
        user={user}
        footerNote={footerNote}
        collapsed={collapsed}
        onToggleCollapsed={() => setCollapsed((current) => !current)}
        history={history}
        onLogout={() => {
          logout();
          navigate("/login", { replace: true });
        }}
      />

      <div
        className="workspaceMain"
        style={{
          position: "relative",
          zIndex: 1,
          display: "flex",
          flexDirection: "column",
          flex: 1,
          minHeight: 0,
          overflow: "hidden",
        }}
      >
        <Header
          title={headerTitle}
          statusLabel={statusLabel}
          searchValue={searchValue}
          onSearchChange={onSearchChange}
          searchPlaceholder={searchPlaceholder}
          user={user}
          secondaryAction={secondaryAction}
          profileMenuItems={profileMenuItems}
          compact={isChatRoute}
          onLogout={() => {
            logout();
            navigate("/login", { replace: true });
          }}
        />
        <main
          className={`workspaceContent ${isChatRoute ? "workspaceContentChat" : ""}`}
          style={{
            display: "flex",
            flexDirection: "column",
            flex: 1,
            minHeight: 0,
            position: "relative",
            overflow: isChatRoute ? "hidden" : "auto",
            zIndex: 1,
          }}
        >
          {children}
        </main>
      </div>
    </div>
  );
}
