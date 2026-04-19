import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import GlassCard from "../cards/GlassCard";

const PIE_COLORS = ["#10b981", "#4f8cff", "#26c6c3", "#7c6bff", "#f59e0b"];

function ChartTooltipContent({ active, payload, label }) {
  if (!active || !payload?.length) return null;

  return (
    <div className="chartTooltip">
      {label && <div className="chartTooltipLabel">{label}</div>}
      {payload.map((entry, index) => (
        <div key={index} style={{ display: "flex", alignItems: "center", gap: 8, marginTop: 4 }}>
          <span
            style={{
              display: "inline-block",
              width: 8,
              height: 8,
              borderRadius: 2,
              background: entry.color,
              flexShrink: 0,
            }}
          />
          <span className="chartTooltipValue">{entry.value}</span>
        </div>
      ))}
    </div>
  );
}

export default function PlatformCharts({ queryTrend, documentUsage, requestBreakdown }) {
  return (
    <div className="chartGrid">
      {/* Query trend line chart */}
      <GlassCard
        eyebrow="Usage"
        title="Query trends"
        description="How often teams are using DockTalk Assistant."
      >
        <div className="chartFrame">
          <ResponsiveContainer width="100%" height={220}>
            <LineChart data={queryTrend} margin={{ top: 4, right: 4, left: -20, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.08)" vertical={false} />
              <XAxis
                dataKey="date"
                stroke="transparent"
                tick={{ fill: "#6b7491", fontSize: 11 }}
                tickLine={false}
                axisLine={false}
              />
              <YAxis
                stroke="transparent"
                tick={{ fill: "#6b7491", fontSize: 11 }}
                tickLine={false}
                axisLine={false}
              />
              <Tooltip content={<ChartTooltipContent />} cursor={{ stroke: "rgba(79,140,255,0.16)", strokeWidth: 1 }} />
              <Line
                type="monotone"
                dataKey="queries"
                stroke="#4f8cff"
                strokeWidth={2.5}
                dot={{ fill: "#26c6c3", r: 4, strokeWidth: 0 }}
                activeDot={{ r: 6, fill: "#4f8cff", strokeWidth: 0 }}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </GlassCard>

      {/* Document usage bar chart */}
      <GlassCard
        eyebrow="Library"
        title="Most accessed documents"
        description="Top document usage based on answer references."
      >
        <div className="chartFrame">
          <ResponsiveContainer width="100%" height={220}>
            <BarChart data={documentUsage} margin={{ top: 4, right: 4, left: -20, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.08)" vertical={false} />
              <XAxis
                dataKey="name"
                stroke="transparent"
                tick={{ fill: "#6b7491", fontSize: 11 }}
                tickLine={false}
                axisLine={false}
              />
              <YAxis
                stroke="transparent"
                tick={{ fill: "#6b7491", fontSize: 11 }}
                tickLine={false}
                axisLine={false}
              />
              <Tooltip content={<ChartTooltipContent />} cursor={{ fill: "rgba(79,140,255,0.07)" }} />
              <Bar
                dataKey="usage"
                fill="#26c6c3"
                radius={[8, 8, 0, 0]}
                maxBarSize={40}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </GlassCard>

      {/* Request breakdown pie chart */}
      <GlassCard
        eyebrow="Services"
        title="Request breakdown"
        description="Open, in-review, and resolved employee service requests."
      >
        <div className="chartFrame" style={{ display: "flex", justifyContent: "center" }}>
          <ResponsiveContainer width="100%" height={220}>
            <PieChart>
              <Pie
                data={requestBreakdown}
                dataKey="value"
                nameKey="name"
                innerRadius={52}
                outerRadius={84}
                paddingAngle={5}
                strokeWidth={0}
              >
                {requestBreakdown.map((entry, index) => (
                  <Cell key={entry.name} fill={PIE_COLORS[index % PIE_COLORS.length]} />
                ))}
              </Pie>
              <Tooltip content={<ChartTooltipContent />} />
              <Legend
                iconType="circle"
                iconSize={8}
                wrapperStyle={{ fontSize: 12, color: "var(--text-muted)" }}
              />
            </PieChart>
          </ResponsiveContainer>
        </div>
      </GlassCard>
    </div>
  );
}
