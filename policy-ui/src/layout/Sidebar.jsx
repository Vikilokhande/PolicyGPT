import { useState } from "react";
import {
  BarChart3,
  Briefcase,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  FileText,
  LogOut,
  MessageSquare,
  Settings,
  Sparkles,
  Upload,
  Users,
} from "lucide-react";
import { NavLink, useNavigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext";
import { portalConfigs } from "../dashboard/portalConfig";
import ChatHistory from "../chat/ChatHistory";

const iconMap = {
  BarChart3,
  Briefcase,
  FileText,
  MessageSquare,
  Settings,
  Upload,
  Users,
};

function WorkspaceSidebarMode({
  appName,
  workspaceName,
  navItems,
  user,
  footerNote,
  collapsed,
  onToggleCollapsed,
  history,
}) {
  const [historyExpanded, setHistoryExpanded] = useState(true);

  return (
    <aside className={`workspaceSidebar ${collapsed ? "workspaceSidebarCollapsed" : ""}`}>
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

      <nav className="sidebarNav">
        {navItems.map((item) => {
          const Icon = iconMap[item.icon] || FileText;

          return (
            <NavLink
              key={item.to}
              to={item.to}
              className={({ isActive }) =>
                `sidebarLink ${isActive ? "sidebarLinkActive" : ""} ${collapsed ? "sidebarLinkCollapsed" : ""}`
              }
              title={item.label}
            >
              <Icon size={18} />
              {!collapsed ? <span>{item.label}</span> : null}
            </NavLink>
          );
        })}
      </nav>

      {history ? (
        <div className="sidebarHistoryDock">
          <div className="sidebarHistoryControls">
            <button
              type="button"
              className={`primaryButton ${collapsed ? "sidebarNewChatCollapsed" : "fullWidth"}`}
              onClick={history.onNewChat}
              title="New chat"
            >
              {collapsed ? "+" : "New Chat"}
            </button>

            {!collapsed ? (
              <button
                type="button"
                className="iconButton iconButtonSmall"
                onClick={() => setHistoryExpanded((current) => !current)}
                aria-label={historyExpanded ? "Collapse chat history" : "Expand chat history"}
                title={historyExpanded ? "Collapse chat history" : "Expand chat history"}
              >
                <ChevronDown
                  size={16}
                  style={{
                    transform: historyExpanded ? "rotate(0deg)" : "rotate(-90deg)",
                    transition: "transform 0.2s ease",
                  }}
                />
              </button>
            ) : null}
          </div>

          {collapsed || historyExpanded ? (
            <>
              {!collapsed ? (
                <div className="sidebarSectionHeader">
                  <strong>Chat History</strong>
                  <span>{history.sessions.length} sessions</span>
                </div>
              ) : null}

              <ChatHistory
                sessions={history.sessions}
                activeSessionId={history.activeSessionId}
                searchTerm={history.searchTerm}
                onSearchChange={history.onSearchChange}
                onSelectSession={history.onSelectSession}
                onRenameSession={history.onRenameSession}
                onDeleteSession={history.onDeleteSession}
                collapsed={collapsed}
              />
            </>
          ) : null}
        </div>
      ) : null}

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

        {!collapsed && footerNote ? <small className="sidebarNote">{footerNote}</small> : null}
      </div>
    </aside>
  );
}

function LegacySidebar({
  portal,
  collapsed,
  activeSection,
  onToggleCollapse,
  onSelectSection,
}) {
  const { user, logout } = useAuth();
  const navigate = useNavigate();
  const config = portalConfigs[portal];

  return (
    <aside className={`docktalkSidebar ${collapsed ? "docktalkSidebarCollapsed" : ""}`}>
      <div className="docktalkSidebarHeader">
        <div className="docktalkBrandMark">
          <Sparkles size={18} />
        </div>
        {!collapsed ? (
          <div className="docktalkBrandCopy">
            <strong>DockTalk Assistant</strong>
            <span>Enterprise Document Intelligence Platform</span>
          </div>
        ) : null}
        <button type="button" className="softIconButton" onClick={onToggleCollapse}>
          {collapsed ? <ChevronRight size={16} /> : <ChevronLeft size={16} />}
        </button>
      </div>

      <div className="docktalkPortalPill">
        <span>{config.portalName}</span>
      </div>

      <nav className="docktalkSidebarNav">
        {config.sections.map((group) => (
          <div key={group.heading} className="docktalkSidebarGroup">
            {!collapsed ? <p>{group.heading}</p> : null}
            {group.items.map((item) => {
              const Icon = item.icon;

              return (
                <button
                  key={item.id}
                  type="button"
                  className={`docktalkNavItem ${activeSection === item.id ? "docktalkNavItemActive" : ""}`}
                  onClick={() => onSelectSection(item.id)}
                  title={item.label}
                >
                  <Icon size={18} />
                  {!collapsed ? <span>{item.label}</span> : null}
                </button>
              );
            })}
          </div>
        ))}
      </nav>

      <div className="docktalkSidebarFooter">
        {!collapsed ? (
          <div className="docktalkSidebarUser">
            <strong>{user?.name || user?.username}</strong>
            <span>{user?.email || user?.username}</span>
          </div>
        ) : null}
        <button
          type="button"
          className="docktalkNavItem docktalkNavItemGhost"
          onClick={() => {
            logout();
            navigate("/login", { replace: true });
          }}
        >
          <LogOut size={18} />
          {!collapsed ? <span>Logout</span> : null}
        </button>
      </div>
    </aside>
  );
}

export default function Sidebar(props) {
  if (props.navItems) {
    return <WorkspaceSidebarMode {...props} />;
  }

  return <LegacySidebar {...props} />;
}
