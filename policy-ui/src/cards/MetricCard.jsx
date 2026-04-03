import { memo } from "react";

function MetricCard({ icon: Icon, label, value, trend, tone = "blue" }) {
  return (
    <article className={`metricCard metricCard${tone[0].toUpperCase()}${tone.slice(1)}`}>
      <div className="metricCardIcon">
        <Icon size={18} strokeWidth={2} />
      </div>
      <div className="metricCardContent">
        <span>{label}</span>
        <strong>{value}</strong>
        <small>{trend}</small>
      </div>
    </article>
  );
}

export default memo(MetricCard);
