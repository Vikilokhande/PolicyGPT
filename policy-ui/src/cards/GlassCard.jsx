export default function GlassCard({
  eyebrow,
  title,
  description,
  actions,
  children,
  className = "",
}) {
  return (
    <section className={`glassCard ${className}`.trim()}>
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
      <div className="glassCardBody">{children}</div>
    </section>
  );
}
