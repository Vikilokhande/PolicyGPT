import { useMemo, useState } from "react";
import IconButton from "./IconButton";

export default function Dropdown({
  label,
  icon = "chevronDown",
  items = [],
}) {
  const [open, setOpen] = useState(false);
  const safeItems = useMemo(() => items.filter(Boolean), [items]);

  return (
    <div className="dropdown">
      <IconButton
        icon={icon}
        label={label}
        quiet
        onClick={() => setOpen((current) => !current)}
      />
      {open ? (
        <div className="dropdownMenu">
          {safeItems.map((item) => (
            <button
              key={item.label}
              type="button"
              className="dropdownItem"
              onClick={() => {
                item.onClick?.();
                setOpen(false);
              }}
            >
              {item.label}
            </button>
          ))}
        </div>
      ) : null}
    </div>
  );
}
