import { Bell, ShieldCheck } from "lucide-react";
import GlobalSearch from "../search/GlobalSearch";
import { isManagementRole, normalizeRole } from "../utils/roles";
import ProfileMenu from "../ui/ProfileMenu";

function getWorkspaceSubtitle(role) {
  const normalizedRole = normalizeRole(role);

  if (normalizedRole === "hr") {
    return "HR workspace";
  }

  if (isManagementRole(normalizedRole)) {
    return "Management workspace";
  }

  return "Employee workspace";
}

export default function Header({
  title,
  statusLabel,
  searchValue,
  onSearchChange,
  searchPlaceholder,
  user,
  secondaryAction,
  profileMenuItems,
  compact = false,
  onLogout,
}) {
  return (
    <header
      className={`workspaceHeader ${compact ? "workspaceHeaderCompact" : ""}`}
      style={{
        flexShrink: 0,
        position: "relative",
        zIndex: 3,
      }}
    >
      <div className="headerTitle" style={{ minWidth: 0 }}>
        <h2>{title}</h2>
        <div className="statusPill" style={{ whiteSpace: "nowrap" }}>
          <ShieldCheck size={14} />
          <span>{statusLabel}</span>
        </div>
      </div>

      <div className="headerActions" style={{ minWidth: 0 }}>
        <GlobalSearch
          value={searchValue}
          onChange={onSearchChange}
          placeholder={searchPlaceholder}
          compact={compact}
        />

        {secondaryAction ? (
          <button type="button" className="primaryButton" onClick={secondaryAction.onClick}>
            {secondaryAction.label}
          </button>
        ) : null}

        <button type="button" className="iconButton" aria-label="Notifications">
          <Bell size={16} />
        </button>

        <ProfileMenu
          user={user}
          subtitle={getWorkspaceSubtitle(user?.role)}
          items={profileMenuItems}
          onLogout={onLogout}
        />
      </div>
    </header>
  );
}
