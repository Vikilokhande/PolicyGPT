import { memo } from "react";

/**
 * Enhanced GlassCard with optional loading skeleton, accent line, and click handler.
 * @param {{ eyebrow?: string, title?: string, description?: string, actions?: React.ReactNode,
 *           children?: React.ReactNode, className?: string, loading?: boolean,
 *           accent?: boolean, onClick?: () => void }} props
 */
function GlassCard({
  eyebrow,
  title,
  description,
  actions,
  children,
  className = "",
  loading = false,
  accent = false,
  onClick,
}) {
  const classes = [
    "glassCard",
    accent ? "glassCardAccent" : "",
    onClick ? "glassCardClickable" : "",
    className,
  ]
    .filter(Boolean)
    .join(" ");

  return (
    <section className={classes} onClick={onClick} role={onClick ? "button" : undefined} tabIndex={onClick ? 0 : undefined}>
      {(eyebrow || title || description || actions) && (
        <header className="glassCardHeader">
          <div>
            {eyebrow ? <p className="glassCardEyebrow">{eyebrow}</p> : null}
            {title ? <h3>{title}</h3> : null}
            {description ? <p className="glassCardDescription">{description}</p> : null}
          </div>
          {actions ? <div className="glassCardActions">{actions}</div> : null}
        </header>
      )}
      <div className="glassCardBody">
        {loading ? (
          <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <div className="skeletonPulse skeletonTitle" />
            <div className="skeletonPulse skeletonText" />
            <div className="skeletonPulse skeletonBlock" style={{ height: 80 }} />
          </div>
        ) : (
          children
        )}
      </div>
    </section>
  );
}

export default memo(GlassCard);
