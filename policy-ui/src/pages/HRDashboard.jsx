import { Activity, BarChart3, FileText, SearchCheck, Users } from "lucide-react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import ChartCard from "../analytics/ChartCard";
import StatCard from "../admin/StatCard";

export default function HRDashboard({ snapshot }) {
  return (
    <div className="pageStack">
      <div className="heroPanel heroPanelAdmin">
        <div className="heroPanelCopy">
          <span className="eyebrow">Analytics dashboard</span>
          <h1>Operational visibility for HR and policy teams.</h1>
          <p>
            Review activity, query volume, uploaded documents, and the topics employees
            search for most often.
          </p>
        </div>
        <div className="heroPanelAside">
          <div className="surfaceStat">
            <strong>{snapshot.topTopics[0]?.topic || "No topic yet"}</strong>
            <span>Most searched topic</span>
          </div>
          <div className="surfaceStat">
            <strong>{snapshot.requests.filter((request) => request.status === "open").length}</strong>
            <span>Open HR requests</span>
          </div>
        </div>
      </div>

      <div className="statGrid">
        {snapshot.metrics.map((metric, index) => {
          const icons = [Users, Activity, SearchCheck, FileText];
          const Icon = icons[index] || BarChart3;

          return (
            <StatCard
              key={metric.label}
              icon={Icon}
              tone={metric.tone}
              label={metric.label}
              value={metric.value}
            />
          );
        })}
      </div>

      <div className="chartGrid">
        <ChartCard title="Queries per day" subtitle="Recent employee question activity">
          <ResponsiveContainer width="100%" height={260}>
            <AreaChart data={snapshot.queryTrend}>
              <defs>
                <linearGradient id="queriesGradient" x1="0" x2="0" y1="0" y2="1">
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
                fill="url(#queriesGradient)"
                strokeWidth={2}
              />
            </AreaChart>
          </ResponsiveContainer>
        </ChartCard>

        <ChartCard title="Top topics" subtitle="What employees search for most">
          <div className="rankList">
            {snapshot.topTopics.map((topic) => (
              <div key={topic.topic} className="rankItem">
                <strong>{topic.topic}</strong>
                <span>{topic.value} searches</span>
              </div>
            ))}
          </div>
        </ChartCard>

        <ChartCard title="Top queries" subtitle="Most recent question prompts">
          <div className="rankList">
            {snapshot.topQueries.map((query) => (
              <div key={query.id} className="rankItem">
                <strong>{query.content}</strong>
                <span>{query.userKey}</span>
              </div>
            ))}
          </div>
        </ChartCard>
      </div>
    </div>
  );
}
