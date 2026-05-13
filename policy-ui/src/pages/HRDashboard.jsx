import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

function MetricTile({ label, value }) {
  return (
    <div
      style={{
        padding: "16px 18px",
        borderRadius: 12,
        background: "rgba(255,255,255,0.03)",
        border: "1px solid rgba(255,255,255,0.06)",
        display: "flex",
        justifyContent: "space-between",
        alignItems: "center",
      }}
    >
      <span style={{
        fontSize: 13, color: "#8e8ea0", fontWeight: 500,
        textTransform: "uppercase", letterSpacing: "0.04em",
      }}>
        {label}
      </span>
      <strong style={{ fontSize: 24, fontWeight: 700, color: "#ececf1" }}>
        {value}
      </strong>
    </div>
  );
}

function RankedList({ title, subtitle, items, valueSuffix }) {
  return (
    <div style={{
      padding: 18, borderRadius: 12,
      background: "rgba(255,255,255,0.03)",
      border: "1px solid rgba(255,255,255,0.06)",
    }}>
      <h3 style={{ margin: "0 0 2px", fontSize: 15, fontWeight: 600, color: "#ececf1" }}>
        {title}
      </h3>
      <p style={{ margin: "0 0 14px", fontSize: 13, color: "#8e8ea0" }}>
        {subtitle}
      </p>

      {items.length ? (
        <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
          {items.map((item) => (
            <div
              key={item.label || item.topic}
              style={{
                display: "flex", justifyContent: "space-between", alignItems: "center",
                padding: "10px 12px", borderRadius: 8,
                background: "rgba(255,255,255,0.03)",
                border: "1px solid rgba(255,255,255,0.04)",
              }}
            >
              <span style={{ fontSize: 14, fontWeight: 500, color: "#ececf1" }}>
                {item.label || item.topic}
              </span>
              <span style={{ fontSize: 13, color: "#8e8ea0" }}>
                {item.value} {valueSuffix}
              </span>
            </div>
          ))}
        </div>
      ) : (
        <div style={{ padding: "24px 16px", textAlign: "center" }}>
          <div style={{ fontSize: 14, fontWeight: 500, color: "#ececf1", marginBottom: 4 }}>
            No data yet
          </div>
          <div style={{ fontSize: 13, color: "#6b6b7b" }}>
            Activity will appear here as users interact with the workspace.
          </div>
        </div>
      )}
    </div>
  );
}

export default function HRDashboard({ snapshot }) {
  return (
    <div style={{ padding: 24, display: "flex", flexDirection: "column", gap: 18 }}>
      <div>
        <h2 style={{ margin: "0 0 4px", fontSize: 20, fontWeight: 600, color: "#ececf1" }}>
          HR Workspace Insights
        </h2>
        <p style={{ margin: 0, fontSize: 14, color: "#8e8ea0" }}>
          Monitor usage, queries, and recent activity.
        </p>
      </div>

      {/* Metric tiles */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(4, minmax(0, 1fr))", gap: 10 }}>
        {snapshot.metrics.map((metric) => (
          <MetricTile key={metric.label} label={metric.label} value={metric.value} />
        ))}
      </div>

      {/* Chart */}
      <div style={{
        padding: 18, borderRadius: 12,
        background: "rgba(255,255,255,0.03)",
        border: "1px solid rgba(255,255,255,0.06)",
      }}>
        <h3 style={{ margin: "0 0 2px", fontSize: 15, fontWeight: 600, color: "#ececf1" }}>
          Queries Per Day
        </h3>
        <p style={{ margin: "0 0 16px", fontSize: 13, color: "#8e8ea0" }}>
          Recent employee question activity.
        </p>

        <ResponsiveContainer width="100%" height={220}>
          <AreaChart data={snapshot.queryTrend}>
            <defs>
              <linearGradient id="queriesGradientCompact" x1="0" x2="0" y1="0" y2="1">
                <stop offset="0%" stopColor="#5b9cf6" stopOpacity={0.3} />
                <stop offset="100%" stopColor="#5b9cf6" stopOpacity={0.02} />
              </linearGradient>
            </defs>
            <CartesianGrid stroke="rgba(255,255,255,0.04)" vertical={false} />
            <XAxis dataKey="label" tick={{ fill: "#6b6b7b", fontSize: 11 }} axisLine={false} tickLine={false} />
            <YAxis tick={{ fill: "#6b6b7b", fontSize: 11 }} allowDecimals={false} axisLine={false} tickLine={false} />
            <Tooltip
              contentStyle={{
                background: "#1a1b26",
                border: "1px solid rgba(255,255,255,0.08)",
                borderRadius: 10,
                fontSize: 13,
              }}
            />
            <Area
              type="monotone"
              dataKey="value"
              stroke="#5b9cf6"
              fill="url(#queriesGradientCompact)"
              strokeWidth={2}
            />
          </AreaChart>
        </ResponsiveContainer>
      </div>

      {/* Ranked lists */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(2, minmax(0, 1fr))", gap: 16 }}>
        <RankedList
          title="Top Topics"
          subtitle="What employees search for most."
          items={snapshot.topTopics}
          valueSuffix="searches"
        />
        <RankedList
          title="Recent Activity"
          subtitle="Most active people and request/query volume."
          items={snapshot.userActivity}
          valueSuffix="interactions"
        />
      </div>
    </div>
  );
}
