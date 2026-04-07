const ICONS = {
  plus: (
    <path
      d="M12 5v14M5 12h14"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
    />
  ),
  collapse: (
    <path
      d="M15 6l-6 6 6 6"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
    />
  ),
  expand: (
    <path
      d="M9 6l6 6-6 6"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
    />
  ),
  chat: (
    <path
      d="M6 8.5A2.5 2.5 0 0 1 8.5 6h7A2.5 2.5 0 0 1 18 8.5v4A2.5 2.5 0 0 1 15.5 15H11l-3.5 3V15H8.5A2.5 2.5 0 0 1 6 12.5z"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinejoin="round"
    />
  ),
  documents: (
    <path
      d="M8 5h6l3 3v11a1 1 0 0 1-1 1H8a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1zm5 0v4h4"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinejoin="round"
      strokeLinecap="round"
    />
  ),
  briefcase: (
    <path
      d="M8 8V7a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v1m-11 2h14v7a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2z"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinejoin="round"
      strokeLinecap="round"
    />
  ),
  settings: (
    <path
      d="M12 8.5A3.5 3.5 0 1 0 12 15.5A3.5 3.5 0 1 0 12 8.5zM19 12l-1.42.55a5.9 5.9 0 0 1-.38.93l.63 1.39-1.5 1.5-1.39-.63a5.9 5.9 0 0 1-.93.38L12 19l-1.62-.88a5.9 5.9 0 0 1-.93-.38l-1.39.63-1.5-1.5.63-1.39a5.9 5.9 0 0 1-.38-.93L5 12l1.81-.55a5.9 5.9 0 0 1 .38-.93l-.63-1.39 1.5-1.5 1.39.63c.3-.16.61-.29.93-.38L12 5l1.62.88c.32.09.63.22.93.38l1.39-.63 1.5 1.5-.63 1.39c.16.3.29.61.38.93z"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.4"
      strokeLinejoin="round"
      strokeLinecap="round"
    />
  ),
  user: (
    <path
      d="M12 12a3.5 3.5 0 1 0-3.5-3.5A3.5 3.5 0 0 0 12 12zm-6 7a6 6 0 0 1 12 0"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
    />
  ),
  logout: (
    <path
      d="M14 8l4 4-4 4M18 12H9M10 5H7a1 1 0 0 0-1 1v12a1 1 0 0 0 1 1h3"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
    />
  ),
  delete: (
    <path
      d="M6 7h12M9 7V5h6v2m-7 3v6m4-6v6m4-6v6M8 7l.7 11.2A1 1 0 0 0 9.7 19h4.6a1 1 0 0 0 1-.8L16 7"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.6"
      strokeLinecap="round"
      strokeLinejoin="round"
    />
  ),
  edit: (
    <path
      d="M4 20h4l10-10-4-4L4 16zm9-13l4 4"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
    />
  ),
  refresh: (
    <path
      d="M20 6v5h-5M4 18v-5h5m10.5-1A7 7 0 0 0 8 6.5M4.5 12A7 7 0 0 0 16 17.5"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
    />
  ),
  spinner: (
    <>
      <circle
        cx="12"
        cy="12"
        r="8"
        fill="none"
        stroke="currentColor"
        strokeOpacity="0.25"
        strokeWidth="1.8"
      />
      <path
        d="M12 4a8 8 0 0 1 8 8"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinecap="round"
      />
    </>
  ),
  copy: (
    <path
      d="M9 9h9v10H9zM6 15H5a1 1 0 0 1-1-1V5a1 1 0 0 1 1-1h9a1 1 0 0 1 1 1v1"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.7"
      strokeLinecap="round"
      strokeLinejoin="round"
    />
  ),
  attachment: (
    <path
      d="M8.5 12.5l5.2-5.2a3 3 0 1 1 4.24 4.24l-7.08 7.08a4.5 4.5 0 1 1-6.36-6.36l7.43-7.43"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
    />
  ),
  chevronDown: (
    <path
      d="M7 10l5 5 5-5"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
    />
  ),
};

function Icon({ icon, className = "" }) {
  return (
    <svg
      viewBox="0 0 24 24"
      aria-hidden="true"
      className={["iconGlyph", className].filter(Boolean).join(" ")}
    >
      {ICONS[icon] || ICONS.chat}
    </svg>
  );
}

export default function IconButton({
  icon,
  label,
  title,
  active = false,
  compact = false,
  quiet = false,
  iconOnly = false,
  onClick,
  disabled = false,
  className = "",
  iconClassName = "",
  type = "button",
}) {
  return (
    <button
      type={type}
      className={[
        "iconButton",
        active ? "iconButtonActive" : "",
        compact ? "iconButtonCompact" : "",
        quiet ? "iconButtonQuiet" : "",
        iconOnly ? "iconButtonIconOnly" : "",
        className,
      ]
        .filter(Boolean)
        .join(" ")}
      onClick={onClick}
      disabled={disabled}
      title={title || label}
      aria-label={label}
    >
      <Icon icon={icon} className={iconClassName} />
      {label && !iconOnly ? <span className="iconButtonLabel">{label}</span> : null}
    </button>
  );
}
