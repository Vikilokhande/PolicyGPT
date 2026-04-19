import { ChevronRight } from "lucide-react";

/**
 * Breadcrumb navigation bar.
 * @param {{ items: Array<{label: string, onClick?: () => void}> }} props
 */
export default function Breadcrumb({ items = [] }) {
  return (
    <nav className="breadcrumb" aria-label="Breadcrumb">
      {items.map((item, index) => {
        const isLast = index === items.length - 1;
        return (
          <div key={item.label} className="breadcrumbItem">
            {index > 0 && (
              <ChevronRight size={12} className="breadcrumbSep" aria-hidden="true" />
            )}
            {!isLast && item.onClick ? (
              <button
                type="button"
                className="breadcrumbLink"
                onClick={item.onClick}
              >
                {item.label}
              </button>
            ) : (
              <span>{item.label}</span>
            )}
          </div>
        );
      })}
    </nav>
  );
}
