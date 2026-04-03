import { Search } from "lucide-react";

export default function GlobalSearch({
  value,
  onChange,
  placeholder = "Search",
}) {
  return (
    <label className="headerSearch">
      <Search size={16} />
      <input
        value={value}
        onChange={(event) => onChange?.(event.target.value)}
        placeholder={placeholder}
      />
    </label>
  );
}
