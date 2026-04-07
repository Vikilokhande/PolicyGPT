export default function Modal({
  open,
  title,
  subtitle,
  onClose,
  children,
}) {
  if (!open) {
    return null;
  }

  return (
    <div className="modalLayer" role="dialog" aria-modal="true" aria-label={title}>
      <button
        type="button"
        className="modalBackdrop"
        aria-label="Close panel"
        onClick={onClose}
      />
      <aside className="modalPanel">
        <header className="modalHeader">
          <div>
            <h2>{title}</h2>
            {subtitle ? <p>{subtitle}</p> : null}
          </div>
          <button type="button" className="modalClose" onClick={onClose} aria-label="Close">
            x
          </button>
        </header>
        <div className="modalContent">{children}</div>
      </aside>
    </div>
  );
}
