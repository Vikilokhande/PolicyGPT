import { memo } from "react";
import { FileQuestion } from "lucide-react";

/**
 * Reusable empty state component.
 * @param {{ icon?: React.ElementType, title: string, description?: string, action?: React.ReactNode }} props
 */
function EmptyState({ icon: Icon = FileQuestion, title, description, action }) {
  return (
    <div className="emptyStateShell" role="status">
      <div className="emptyStateIconWrap">
        <Icon size={30} strokeWidth={1.5} />
      </div>
      <div>
        <h3>{title}</h3>
        {description && <p style={{ marginTop: 8 }}>{description}</p>}
      </div>
      {action && <div>{action}</div>}
    </div>
  );
}

export default memo(EmptyState);
