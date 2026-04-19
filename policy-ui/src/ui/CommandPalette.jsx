import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  BarChart3,
  Briefcase,
  FileText,
  LayoutDashboard,
  MessageSquareText,
  Search,
  Settings,
  Upload,
  Users,
  X,
} from "lucide-react";
import { createPortal } from "react-dom";

const ICON_MAP = {
  dashboard: LayoutDashboard,
  assistant: MessageSquareText,
  upload: Upload,
  library: FileText,
  analytics: BarChart3,
  settings: Settings,
  users: Users,
  requests: Briefcase,
};

const ALL_ITEMS = [
  // Navigate group
  { group: "Navigate", id: "dashboard", label: "Dashboard", hint: "Overview & metrics" },
  { group: "Navigate", id: "assistant", label: "Assistant", hint: "Chat workspace" },
  { group: "Navigate", id: "library", label: "Policy Library", hint: "Browse & search docs" },
  { group: "Navigate", id: "upload", label: "Upload Document", hint: "Add a new policy" },
  { group: "Navigate", id: "analytics", label: "Analytics", hint: "Usage & trends" },
  { group: "Navigate", id: "requests", label: "Requests", hint: "Employee service requests" },
  // Actions group
  { group: "Actions", id: "settings", label: "Settings", hint: "System configuration" },
];

function fuzzyMatch(query, text) {
  if (!query) {
    return true;
  }

  const q = query.toLowerCase();
  return text.toLowerCase().includes(q);
}

/**
 * ⌘K Command palette overlay for quick navigation and actions.
 * @param {{ open: boolean, onClose: () => void, onNavigate: (id: string) => void, portal?: HTMLElement }} props
 */
export default function CommandPalette({ open, onClose, onNavigate, portal }) {
  const [query, setQuery] = useState("");
  const [activeIndex, setActiveIndex] = useState(0);
  const inputRef = useRef(null);

  const results = useMemo(() => {
    return ALL_ITEMS.filter((item) => fuzzyMatch(query, `${item.label} ${item.hint}`));
  }, [query]);

  const groupedResults = useMemo(() => {
    const groups = {};

    results.forEach((item) => {
      if (!groups[item.group]) {
        groups[item.group] = [];
      }

      groups[item.group].push(item);
    });

    return Object.entries(groups);
  }, [results]);

  const flatResults = useMemo(() => results, [results]);

  const handleSelect = useCallback(
    (id) => {
      onNavigate?.(id);
      onClose?.();
      setQuery("");
    },
    [onClose, onNavigate]
  );

  useEffect(() => {
    setActiveIndex(0);
  }, [query]);

  useEffect(() => {
    if (open) {
      window.setTimeout(() => inputRef.current?.focus(), 50);
      setQuery("");
      setActiveIndex(0);
    }
  }, [open]);

  useEffect(() => {
    if (!open) {
      return;
    }

    function handleKey(event) {
      if (event.key === "Escape") {
        onClose?.();
      } else if (event.key === "ArrowDown") {
        event.preventDefault();
        setActiveIndex((i) => Math.min(i + 1, flatResults.length - 1));
      } else if (event.key === "ArrowUp") {
        event.preventDefault();
        setActiveIndex((i) => Math.max(i - 1, 0));
      } else if (event.key === "Enter") {
        const selected = flatResults[activeIndex];

        if (selected) {
          handleSelect(selected.id);
        }
      }
    }

    document.addEventListener("keydown", handleKey);
    return () => document.removeEventListener("keydown", handleKey);
  }, [activeIndex, flatResults, handleSelect, onClose, open]);

  if (!open) {
    return null;
  }

  let flatIndex = 0;

  const content = (
    <div
      className="commandPaletteOverlay"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) {
          onClose?.();
        }
      }}
      role="dialog"
      aria-modal="true"
      aria-label="Command palette"
    >
      <div className="commandPalette" role="combobox" aria-expanded="true" aria-haspopup="listbox">
        <div className="commandPaletteSearch">
          <Search size={16} style={{ color: "var(--text-muted)", flexShrink: 0 }} />
          <input
            ref={inputRef}
            type="text"
            placeholder="Search navigation, actions…"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            aria-label="Command palette search"
            aria-autocomplete="list"
          />
          <button
            type="button"
            className="softIconButton"
            onClick={onClose}
            aria-label="Close command palette"
            style={{ width: 28, height: 28 }}
          >
            <X size={14} />
          </button>
        </div>

        <div className="commandPaletteBody" role="listbox">
          {groupedResults.length === 0 && (
            <div style={{ padding: "24px 16px", textAlign: "center", color: "var(--text-muted)", fontSize: 14 }}>
              No results for "{query}"
            </div>
          )}

          {groupedResults.map(([groupName, items]) => (
            <div key={groupName} className="commandPaletteGroup">
              <div className="commandPaletteGroupLabel">{groupName}</div>
              {items.map((item) => {
                const Icon = ICON_MAP[item.id] || FileText;
                const index = flatIndex;
                flatIndex += 1;

                return (
                  <button
                    key={item.id}
                    type="button"
                    className={`commandPaletteItem ${activeIndex === index ? "commandPaletteItemActive" : ""}`}
                    onClick={() => handleSelect(item.id)}
                    onMouseEnter={() => setActiveIndex(index)}
                    role="option"
                    aria-selected={activeIndex === index}
                  >
                    <div className="commandPaletteItemIcon">
                      <Icon size={16} strokeWidth={1.75} />
                    </div>
                    <span className="commandPaletteItemLabel">{item.label}</span>
                    <span className="commandPaletteItemHint">{item.hint}</span>
                  </button>
                );
              })}
            </div>
          ))}
        </div>

        <div className="commandPaletteFooter">
          <span className="kbdHint">
            <kbd className="kbd">↑↓</kbd> Navigate
          </span>
          <span className="kbdHint">
            <kbd className="kbd">↵</kbd> Select
          </span>
          <span className="kbdHint">
            <kbd className="kbd">Esc</kbd> Close
          </span>
        </div>
      </div>
    </div>
  );

  return portal ? createPortal(content, portal) : content;
}
