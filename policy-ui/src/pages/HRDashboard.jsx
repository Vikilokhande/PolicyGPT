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
      className="surfaceStat"
      style={{
        minWidth: 0,
        padding: 16,
        borderRadius: 16,
        background: "rgba(148, 163, 184, 0.05)",
      }}
    >
      <span style={{ fontSize: 12, textTransform: "uppercase", letterSpacing: "0.04em" }}>{label}</span>
      <strong style={{ fontSize: 24, marginTop: 8 }}>{value}</strong>
    </div>
  );
}

function RankedList({ title, subtitle, items, valueSuffix }) {
  return (
    <section className="glassPanel" style={{ padding: 18 }}>
      <div className="sectionHeading" style={{ marginBottom: 12 }}>
        <div>
          <h3>{title}</h3>
          <p>{subtitle}</p>
        </div>
      </div>

      <div className="rankList">
        {items.length ? (
          items.map((item) => (
            <div key={item.label || item.topic} className="rankItem" style={{ padding: 10 }}>
              <strong>{item.label || item.topic}</strong>
              <span>{item.value} {valueSuffix}</span>
            </div>
          ))
        ) : (
          <div className="emptyStateCard">
            <strong>No data yet</strong>
            <span>Activity will appear here as users interact with the workspace.</span>
          </div>
        )}
      </div>
    </section>
  );
}

export default function HRDashboard({ snapshot }) {
  return (
    <div className="pageStack" style={{ gap: 18 }}>
      <div className="sectionHeading" style={{ marginBottom: 0 }}>
        <div>
          <span className="eyebrow">Analytics</span>
          <h3>HR workspace insights</h3>
          <p>Monitor usage, queries, and recent activity in a compact layout.</p>
        </div>
      </div>

      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(4, minmax(0, 1fr))",
          gap: 12,
        }}
      >
        {snapshot.metrics.map((metric) => (
          <MetricTile key={metric.label} label={metric.label} value={metric.value} />
        ))}
      </div>

      <section className="glassPanel" style={{ padding: 18 }}>
        <div className="sectionHeading" style={{ marginBottom: 12 }}>
          <div>
            <h3>Queries per day</h3>
            <p>Recent employee question activity.</p>
          </div>
        </div>

        <ResponsiveContainer width="100%" height={240}>
          <AreaChart data={snapshot.queryTrend}>
            <defs>
              <linearGradient id="queriesGradientCompact" x1="0" x2="0" y1="0" y2="1">
                <stop offset="0%" stopColor="#4f8cff" stopOpacity={0.42} />
                <stop offset="100%" stopColor="#4f8cff" stopOpacity={0.02} />
              </linearGradient>
            </defs>
            <CartesianGrid stroke="rgba(148, 163, 184, 0.14)" vertical={false} />
            <XAxis dataKey="label" tick={{ fill: "#91a4c7", fontSize: 11 }} />
            <YAxis tick={{ fill: "#91a4c7", fontSize: 11 }} allowDecimals={false} />
            <Tooltip
              contentStyle={{
                background: "rgba(8, 15, 28, 0.96)",
                border: "1px solid rgba(148, 163, 184, 0.16)",
                borderRadius: 16,
              }}
            />
            <Area
              type="monotone"
              dataKey="value"
              stroke="#4f8cff"
              fill="url(#queriesGradientCompact)"
              strokeWidth={2}
            />
          </AreaChart>
        </ResponsiveContainer>
      </section>

      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(2, minmax(0, 1fr))",
          gap: 16,
        }}
      >
        <RankedList
          title="Top topics"
          subtitle="What employees search for most."
          items={snapshot.topTopics}
          valueSuffix="searches"
        />

        <RankedList
          title="Recent activity"
          subtitle="Most active people and request/query volume."
          items={snapshot.userActivity}
          valueSuffix="interactions"
        />
      </div>
    </div>
  );
}
