import { useEffect, useMemo, useRef, useState } from "react";
import {
  AudioLines,
  BarChart3,
  Briefcase,
  ChevronLeft,
  ChevronRight,
  FileText,
  LogOut,
  MessageSquare,
  Settings,
  Upload,
  UserRound,
  Users,
  X,
} from "lucide-react";
import { NavLink, useLocation } from "react-router-dom";
import ChatHistory from "../chat/ChatHistory";

const iconMap = {
  AudioLines,
  BarChart3,
  Briefcase,
  FileText,
  LogOut,
  MessageSquare,
  Settings,
  Upload,
  UserRound,
  Users,
};

function SidebarItem({ item, collapsed }) {
  const Icon = iconMap[item.icon] || FileText;
  const className = `sidebarLink ${collapsed ? "sidebarLinkCollapsed" : ""} ${item.danger ? "sidebarLinkDanger" : ""} ${item.className || ""}`.trim();

  const inner = item.to ? (
    <NavLink
      key={item.key || item.to}
      to={item.to}
      className={({ isActive }) => `${className} ${isActive ? "sidebarLinkActive" : ""}`}
      title={item.label}
    >
      <Icon size={18} />
      {!collapsed ? <span>{item.label}</span> : null}
    </NavLink>
  ) : (
    <button
      key={item.key || item.label}
      type="button"
      className={className}
      onClick={item.onClick}
      title={item.label}
    >
      <Icon size={18} />
      {!collapsed ? <span>{item.label}</span> : null}
    </button>
  );

  if (collapsed) {
    return (
      <div className="sidebarItemWrap">
        {inner}
        <div className="sidebarTooltip" role="tooltip">{item.label}</div>
      </div>
    );
  }

  return inner;
}

export default function WorkspaceSidebar({
  appName,
  workspaceName,
  sections = [],
  accountItems = [],
  user,
  footerNote,
  collapsed,
  onToggleCollapsed,
  history,
  onLogout,
}) {
  const location = useLocation();
  const historyButtonRef = useRef(null);
  const historyPanelRef = useRef(null);
  const [historyOpen, setHistoryOpen] = useState(false);
  const canStartNewChat = Boolean(history?.onNewChat);
  const isChatRoute = /\/(chat|assistant)(\/|$)/.test(location.pathname);
  const showHistory = Boolean(history?.showHistory !== false && history && isChatRoute);

  useEffect(() => {
    setHistoryOpen(false);
  }, [collapsed, location.pathname]);

  useEffect(() => {
    if (!historyOpen) {
      return undefined;
    }

    function handleOutsidePointer(event) {
      if (
        historyPanelRef.current?.contains(event.target) ||
        historyButtonRef.current?.contains(event.target)
      ) {
        return;
      }

      setHistoryOpen(false);
    }

    document.addEventListener("mousedown", handleOutsidePointer);
    return () => document.removeEventListener("mousedown", handleOutsidePointer);
  }, [historyOpen]);

  const historyPanelStyle = useMemo(
    () => ({
      position: "fixed",
      top: 16,
      bottom: typeof window !== "undefined" && window.innerWidth < 980 ? 16 : 120,
      left: typeof window !== "undefined" && window.innerWidth < 980
        ? 16
        : `calc(${collapsed ? "92px" : "260px"} + 16px)`,
      width: "min(340px, calc(100vw - 32px))",
      maxWidth: "calc(100vw - 32px)",
      display: "flex",
      flexDirection: "column",
      gap: 12,
      padding: 18,
      borderRadius: 18,
      border: "1px solid rgba(255, 255, 255, 0.08)",
      background:
        "linear-gradient(180deg, rgba(12, 18, 30, 0.98), rgba(9, 15, 26, 0.96)), linear-gradient(135deg, rgba(79, 140, 255, 0.08), rgba(38, 198, 195, 0.04))",
      boxShadow: "0 24px 60px rgba(4, 10, 20, 0.34)",
      backdropFilter: "blur(18px)",
      transform: historyOpen ? "translateX(0)" : "translateX(-8px)",
      opacity: historyOpen ? 1 : 0,
      pointerEvents: historyOpen ? "auto" : "none",
      transition: "opacity 0.2s ease, transform 0.2s ease",
      zIndex: 40,
      overflow: "hidden",
    }),
    [collapsed, historyOpen]
  );

  return (
    <aside
      className={`workspaceSidebar ${collapsed ? "workspaceSidebarCollapsed" : ""}`}
      style={{ overflow: "visible", position: "sticky", zIndex: 10 }}
    >
      <div className="sidebarBrand">
        <div className="brandBadge" />
        {!collapsed ? (
          <div>
            <strong>{appName}</strong>
            <span>{workspaceName}</span>
          </div>
        ) : null}
        <button type="button" className="iconButton iconButtonSmall" onClick={onToggleCollapsed}>
          {collapsed ? <ChevronRight size={16} /> : <ChevronLeft size={16} />}
        </button>
      </div>

      {canStartNewChat ? (
        <div
          className="sidebarHistoryDock"
          style={{ flex: "0 0 auto", overflow: "visible", position: "relative" }}
        >
          <div className="sidebarHistoryControls">
            <button
              type="button"
              className={`primaryButton ${collapsed ? "sidebarNewChatCollapsed" : "fullWidth"}`}
              onClick={() => {
                setHistoryOpen(false);
                history.onNewChat?.();
              }}
              title="New chat"
            >
              {collapsed ? "+" : "New Chat"}
            </button>
          </div>

          {showHistory ? (
            <>
              <button
                ref={historyButtonRef}
                type="button"
                className={`sidebarLink ${collapsed ? "sidebarLinkCollapsed" : ""} ${historyOpen ? "sidebarLinkActive" : ""}`}
                onClick={() => setHistoryOpen((current) => !current)}
                title="Chats"
              >
                <MessageSquare size={18} />
                {!collapsed ? <span>Chats</span> : null}
              </button>

              <div
                aria-hidden="true"
                style={{
                  position: "fixed",
                  inset: 0,
                  zIndex: 39,
                  background: historyOpen ? "rgba(3, 8, 16, 0.22)" : "rgba(3, 8, 16, 0)",
                  backdropFilter: historyOpen ? "blur(8px)" : "blur(0px)",
                  pointerEvents: "none",
                  transition: "background 0.2s ease, backdrop-filter 0.2s ease",
                }}
              />

              <div ref={historyPanelRef} style={historyPanelStyle}>
                <div className="sidebarSectionHeader">
                  <strong>Chats</strong>
                  <button
                    type="button"
                    className="iconButton iconButtonSmall"
                    onClick={() => setHistoryOpen(false)}
                    aria-label="Close chat history"
                  >
                    <X size={14} />
                  </button>
                </div>

                <div style={{ minHeight: 0, overflow: "hidden", flex: 1, pointerEvents: "auto" }}>
                  <ChatHistory
                    sessions={history.sessions}
                    activeSessionId={history.activeSessionId}
                    searchTerm={history.searchTerm}
                    onSearchChange={history.onSearchChange}
                    onSelectSession={(sessionId) => {
                      history.onSelectSession?.(sessionId);
                      setHistoryOpen(false);
                    }}
                    onRenameSession={history.onRenameSession}
                    onDeleteSession={history.onDeleteSession}
                    collapsed={false}
                  />
                </div>
              </div>
            </>
          ) : null}
        </div>
      ) : null}

      <div className="sidebarSections" style={{ overflow: "hidden" }}>
        {sections.map((section) => (
          <div key={section.title} className="sidebarSectionGroup">
            {!collapsed ? (
              <div className="sidebarSectionHeader">
                <strong>{section.title}</strong>
              </div>
            ) : null}
            <nav className="sidebarNav">
              {section.items.map((item) => (
                <SidebarItem key={item.key || item.to || item.label} item={item} collapsed={collapsed} />
              ))}
            </nav>
          </div>
        ))}
      </div>

      <div className="sidebarFooter">
        {!collapsed ? (
          <div className="sidebarProfile">
            <div className="profileAvatar">{(user?.name || user?.username || "D").charAt(0)}</div>
            <div>
              <strong>{user?.name || user?.username}</strong>
              <span>{workspaceName}</span>
            </div>
          </div>
        ) : null}

        {accountItems.length ? (
          <div className="sidebarSectionGroup">
            {!collapsed ? (
              <div className="sidebarSectionHeader">
                <strong>Account</strong>
              </div>
            ) : null}
            <nav className="sidebarNav">
              {accountItems.map((item) => (
                <SidebarItem key={item.key || item.to || item.label} item={item} collapsed={collapsed} />
              ))}
              <SidebarItem
                item={{
                  key: "logout",
                  label: "Logout",
                  icon: "LogOut",
                  onClick: onLogout,
                  danger: true,
                }}
                collapsed={collapsed}
              />
            </nav>
          </div>
        ) : null}

        {!collapsed && footerNote ? <small className="sidebarNote">{footerNote}</small> : null}
      </div>
    </aside>
  );
}
