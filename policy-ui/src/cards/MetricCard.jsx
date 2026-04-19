import { memo } from "react";
import { TrendingDown, TrendingUp } from "lucide-react";

/**
 * Renders a tiny 8-point sparkline SVG from an array of values.
 */
function Sparkline({ data = [], color = "#4f8cff" }) {
  if (!data || data.length < 2) {
    return null;
  }

  const max = Math.max(...data);
  const min = Math.min(...data);
  const range = max - min || 1;
  const W = 100;
  const H = 32;
  const step = W / (data.length - 1);

  const points = data
    .map((v, i) => `${i * step},${H - ((v - min) / range) * (H - 4) - 2}`)
    .join(" ");

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      preserveAspectRatio="none"
      className="metricCardSparkline"
      aria-hidden="true"
    >
      <polyline
        points={points}
        fill="none"
        stroke={color}
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
        style={{ opacity: 0.7 }}
      />
    </svg>
  );
}

const TONE_COLORS = {
  blue: "#4f8cff",
  teal: "#26c6c3",
  purple: "#7c6bff",
  cyan: "#38bdf8",
  green: "#10b981",
  slate: "#97a7c4",
};

/**
 * Enhanced MetricCard with sparkline, trend badge, and tone-based glow.
 */
function MetricCard({ icon: Icon, label, value, trend, trendDir, sparkline, tone = "blue" }) {
  const toneClass = tone
    ? `metricCard${tone.charAt(0).toUpperCase()}${tone.slice(1)}`
    : "metricCardBlue";
  const sparkColor = TONE_COLORS[tone] || TONE_COLORS.blue;

  const trendClass =
    trendDir === "up"
      ? "metricCardTrendUp"
      : trendDir === "down"
        ? "metricCardTrendDown"
        : "metricCardTrendNeutral";

  return (
    <article className={`metricCard ${toneClass}`}>
      <div className="metricCardTop">
        {Icon && (
          <div className="metricCardIcon">
            <Icon size={18} strokeWidth={2} />
          </div>
        )}
        <div className="metricCardContent">
          <span>{label}</span>
          <strong>{value ?? "—"}</strong>
        </div>
        {trend && (
          <div className={`metricCardTrend ${trendClass}`}>
            {trendDir === "up" ? (
              <TrendingUp size={11} />
            ) : trendDir === "down" ? (
              <TrendingDown size={11} />
            ) : null}
            {trend}
          </div>
        )}
      </div>
      {sparkline && <Sparkline data={sparkline} color={sparkColor} />}
    </article>
  );
}

export default memo(MetricCard);
