import { Bell, Search, Server } from "lucide-react";

export default function Topbar({
  title,
  subtitle,
  systemStatus,
  actions,
  searchValue = "",
  onSearchChange,
  user,
}) {
  return (
    <header className="docktalkTopbar">
      <div className="docktalkTopbarIdentity">
        <h1>{title}</h1>
        <p>{subtitle}</p>
      </div>

      <div className="docktalkTopbarActions">
        <label className="topbarSearch">
          <Search size={16} />
          <input
            value={searchValue}
            onChange={(event) => onSearchChange?.(event.target.value)}
            placeholder="Search queries, documents, or requests"
          />
        </label>

        <div className="systemStatusBadge">
          <Server size={14} />
          <span>{systemStatus}</span>
        </div>

        {actions}

        <button type="button" className="softIconButton">
          <Bell size={16} />
        </button>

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
