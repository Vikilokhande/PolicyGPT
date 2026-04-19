import { useState, useRef, useEffect } from "react";
import { Bell, ChevronDown, Search, Terminal } from "lucide-react";
import Breadcrumb from "./Breadcrumb";
import { useNavigate } from "react-router-dom";

const WORKSPACE_OPTIONS = [
  { id: "employee", label: "Employee Portal", path: "/employee/chat" },
  { id: "admin", label: "Admin Portal", path: "/admin" },
  { id: "hr", label: "HR Portal", path: "/hr" },
];

export default function Topbar({
  title,
  subtitle,
  systemStatus,
  actions,
  searchValue = "",
  onSearchChange,
  user,
  activeSection,
  breadcrumbItems,
  onOpenCommandPalette,
}) {
  const navigate = useNavigate();
  const [switcherOpen, setSwitcherOpen] = useState(false);
  const switcherRef = useRef(null);

  const portal = user?.role === "admin" ? "admin" : user?.role === "hr" ? "hr" : "employee";
  const currentWorkspace = WORKSPACE_OPTIONS.find((w) => w.id === portal) || WORKSPACE_OPTIONS[0];

  // Close workspace switcher on outside click
  useEffect(() => {
    if (!switcherOpen) return;

    function handleOutside(event) {
      if (!switcherRef.current?.contains(event.target)) {
        setSwitcherOpen(false);
      }
    }

    document.addEventListener("mousedown", handleOutside);
    return () => document.removeEventListener("mousedown", handleOutside);
  }, [switcherOpen]);

  const computedBreadcrumbs = breadcrumbItems || [
    { label: "DockTalk" },
    ...(title ? [{ label: title }] : []),
    ...(activeSection && activeSection !== "dashboard" ? [{ label: activeSection }] : []),
  ];

  return (
    <header className="docktalkTopbar">
      {/* Left side: workspace switcher + breadcrumb */}
      <div style={{ display: "flex", alignItems: "center", gap: 12, minWidth: 0, flex: 1 }}>
        {/* Workspace switcher */}
        <div className="workspaceSwitcher" ref={switcherRef}>
          <button
            type="button"
            className="workspaceSwitcherBtn"
            onClick={() => setSwitcherOpen((o) => !o)}
            aria-haspopup="menu"
            aria-expanded={switcherOpen}
          >
            <span className="workspaceSwitcherDot" />
            {currentWorkspace.label}
            <ChevronDown
              size={13}
              style={{
                transform: switcherOpen ? "rotate(180deg)" : "rotate(0deg)",
                transition: "transform 0.18s ease",
              }}
            />
          </button>

          {switcherOpen && (
            <div className="workspaceSwitcherMenu" role="menu">
              {WORKSPACE_OPTIONS.map((option) => (
                <button
                  key={option.id}
                  type="button"
                  className={`workspaceSwitcherItem ${option.id === portal ? "workspaceSwitcherItemActive" : ""}`}
                  role="menuitem"
                  onClick={() => {
                    setSwitcherOpen(false);
                    navigate(option.path);
                  }}
                >
                  <span
                    style={{
                      width: 6,
                      height: 6,
                      borderRadius: "50%",
                      background:
                        option.id === "admin"
                          ? "var(--blue)"
                          : option.id === "hr"
                            ? "var(--purple)"
                            : "var(--teal)",
                      flexShrink: 0,
                    }}
                  />
                  {option.label}
                </button>
              ))}
            </div>
          )}
        </div>

        {/* Breadcrumb */}
        <div style={{ minWidth: 0, overflow: "hidden" }}>
          <Breadcrumb items={computedBreadcrumbs} />
        </div>
      </div>

      {/* Right side: actions */}
      <div className="docktalkTopbarActions">
        {/* Search bar */}
        <label className="topbarSearch">
          <Search size={13} style={{ flexShrink: 0 }} />
          <input
            value={searchValue}
            onChange={(event) => onSearchChange?.(event.target.value)}
            placeholder="Search…"
            aria-label="Global search"
          />
          {onOpenCommandPalette && (
            <button
              type="button"
              onClick={onOpenCommandPalette}
              className="topbarSearchKbd"
              title="Open command palette (⌘K)"
              style={{ cursor: "pointer", border: "none", background: "transparent", padding: "1px 5px" }}
            >
              ⌘K
            </button>
          )}
        </label>

        {/* System status */}
        {systemStatus && (
          <div className="systemStatusBadge">
            <span className="systemStatusDot" />
            <span>{systemStatus}</span>
          </div>
        )}

        {actions}

        {/* Notification bell */}
        <button
          type="button"
          className="softIconButton"
          aria-label="Notifications"
          title="Notifications"
        >
          <Bell size={15} />
        </button>

        {/* Terminal / command palette quick access */}
        {onOpenCommandPalette && (
          <button
            type="button"
            className="softIconButton"
            onClick={onOpenCommandPalette}
            aria-label="Open command palette"
            title="Command palette (⌘K)"
          >
            <Terminal size={15} />
          </button>
        )}

        {/* User avatar */}
        <div className="topbarProfile">
          <div className="topbarProfileAvatar">
            {(user?.name || user?.username || "D").charAt(0).toUpperCase()}
          </div>
          <div>
            <strong>{user?.name || user?.username || "DockTalk user"}</strong>
            <span>{user?.role || "employee"}</span>
          </div>
        </div>
      </div>
    </header>
  );
}
