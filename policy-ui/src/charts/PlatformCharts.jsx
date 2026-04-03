import {
  Bar,
  BarChart,
  Cell,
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

const PIE_COLORS = ["#22c55e", "#3b82f6", "#06b6d4"];

export default function PlatformCharts({
  queryTrend,
  documentUsage,
  requestBreakdown,
}) {
  return (
    <div className="chartGrid">
      <GlassCard
        eyebrow="Usage"
        title="Query trends"
        description="How often teams are using DockTalk Assistant."
      >
        <div className="chartFrame">
          <ResponsiveContainer width="100%" height={260}>
            <LineChart data={queryTrend}>
              <XAxis dataKey="date" stroke="#6b7280" tickLine={false} axisLine={false} />
              <YAxis stroke="#6b7280" tickLine={false} axisLine={false} />
              <Tooltip />
              <Line
                type="monotone"
                dataKey="queries"
                stroke="#3b82f6"
                strokeWidth={3}
                dot={{ fill: "#22c55e", r: 4 }}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </GlassCard>

      <GlassCard
        eyebrow="Library"
        title="Most accessed documents"
        description="Top document usage based on answer references."
      >
        <div className="chartFrame">
          <ResponsiveContainer width="100%" height={260}>
            <BarChart data={documentUsage}>
              <XAxis dataKey="name" stroke="#6b7280" tickLine={false} axisLine={false} />
              <YAxis stroke="#6b7280" tickLine={false} axisLine={false} />
              <Tooltip />
              <Bar dataKey="usage" fill="#06b6d4" radius={[10, 10, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </GlassCard>

      <GlassCard
        eyebrow="Services"
        title="Request breakdown"
        description="Open, in-review, and resolved employee service requests."
      >
        <div className="chartFrame">
          <ResponsiveContainer width="100%" height={260}>
            <PieChart>
              <Pie
                data={requestBreakdown}
                dataKey="value"
                nameKey="name"
                innerRadius={58}
                outerRadius={92}
                paddingAngle={4}
              >
                {requestBreakdown.map((entry, index) => (
                  <Cell
                    key={entry.name}
                    fill={PIE_COLORS[index % PIE_COLORS.length]}
                  />
                ))}
              </Pie>
              <Tooltip />
            </PieChart>
          </ResponsiveContainer>
        </div>
      </GlassCard>
    </div>
  );
}
