export default function StatusBadge({ status = "default", children }) {
  return (
    <span className={`statusBadge statusBadge${status[0].toUpperCase()}${status.slice(1)}`}>
      {children}
    </span>
  );
}
