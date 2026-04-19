import { createPortal } from "react-dom";
import { X } from "lucide-react";

const SHORTCUTS = [
  { keys: ["⌘", "K"], description: "Open command palette" },
  { keys: ["?"], description: "Show keyboard shortcuts" },
  { keys: ["Esc"], description: "Close any overlay" },
  { keys: ["↑", "↓"], description: "Navigate palette results" },
  { keys: ["↵"], description: "Select palette result" },
  { keys: ["N"], description: "New chat session (in chat view)" },
  { keys: ["⇧", "↵"], description: "New line in chat composer" },
];

/**
 * Keyboard shortcuts reference panel (opened by pressing ?).
 * @param {{ open: boolean, onClose: () => void, portal?: HTMLElement }} props
 */
export default function KeyboardShortcutsPanel({ open, onClose, portal }) {
  if (!open) {
    return null;
  }

  const content = (
    <div
      className="modalLayer"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) {
          onClose?.();
        }
      }}
      role="dialog"
      aria-modal="true"
      aria-label="Keyboard shortcuts"
    >
      <div className="modalBackdrop" />
      <div className="modalPanel" style={{ maxWidth: 540 }}>
        <div className="modalHeader">
          <div>
            <h2 style={{ fontSize: 18, letterSpacing: "-0.03em" }}>Keyboard shortcuts</h2>
            <p>Quick reference for DockTalk keyboard navigation.</p>
          </div>
          <button type="button" className="modalClose" onClick={onClose} aria-label="Close">
            <X size={16} />
          </button>
        </div>
        <div className="modalContent">
          <div className="kbShortcutsPanel">
            {SHORTCUTS.map((shortcut) => (
              <div key={shortcut.description} className="kbShortcutRow">
                <span className="kbShortcutDescription">{shortcut.description}</span>
                <div className="kbShortcutKeys">
                  {shortcut.keys.map((key, index) => (
                    <span key={index}>
                      <kbd className="kbd">{key}</kbd>
                      {index < shortcut.keys.length - 1 && (
                        <span style={{ margin: "0 2px", color: "var(--text-tertiary)", fontSize: 11 }}>+</span>
                      )}
                    </span>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );

  return portal ? createPortal(content, portal) : content;
}
