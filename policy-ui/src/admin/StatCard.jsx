export default function StatCard({ icon: Icon, tone, label, value }) {
  const toneClass = tone ? `statCard${tone[0].toUpperCase() + tone.slice(1)}` : "";

  return (
    <div className={`statCard ${toneClass}`}>
      <div className="statCardIcon">
        <Icon size={18} />
      </div>
      <div>
        <span>{label}</span>
        <strong>{value}</strong>
      </div>
    </div>
  );
}
