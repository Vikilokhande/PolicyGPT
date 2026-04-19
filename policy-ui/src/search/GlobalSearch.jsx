import { Search } from "lucide-react";

export default function GlobalSearch({
  value,
  onChange,
  placeholder = "Search",
  compact = false,
}) {
  return (
    <label className={`headerSearch ${compact ? "headerSearchCompact" : ""}`}>
      <Search size={16} />
      <input
        value={value}
        onChange={(event) => onChange?.(event.target.value)}
        placeholder={placeholder}
      />
    </label>
  );
}
