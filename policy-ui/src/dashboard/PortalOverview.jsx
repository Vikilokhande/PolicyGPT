import {
  Activity,
  Database,
  Files,
  MessageSquareText,
  Sparkles,
} from "lucide-react";
import GlassCard from "../cards/GlassCard";
import MetricCard from "../cards/MetricCard";
import PlatformCharts from "../charts/PlatformCharts";

const ICONS = {
  policies: Files,
  documents: Database,
  embeddings: Sparkles,
  queries: MessageSquareText,
};

const TONES = {
  policies: "blue",
  documents: "cyan",
  embeddings: "green",
  queries: "slate",
};

export default function PortalOverview({
  portalTitle,
  metrics,
  queryTrend,
  documentUsage,
  requestBreakdown,
  recentActivity,
}) {
  return (
    <div className="portalSectionStack">
      <GlassCard
        className="heroCard"
        eyebrow="DockTalk Assistant"
        title={`${portalTitle} workspace`}
        description="Enterprise Document Intelligence Platform"
        actions={
          <div className="heroStatus">
            <Activity size={16} />
            <span>System healthy</span>
          </div>
        }
      >
        <div className="heroCardBody">
          <p>
            Monitor policy intelligence, document processing, and question activity
            from one branded workspace built for employees, admins, and HR.
          </p>
        </div>
      </GlassCard>

      <div className="metricsGrid">
        {metrics.map((metric) => {
          const Icon = ICONS[metric.key] || Activity;
          return (
            <MetricCard
              key={metric.key}
              icon={Icon}
              label={metric.label}
              value={metric.value}
              trend={metric.trend}
              tone={TONES[metric.key] || "slate"}
            />
          );
        })}
      </div>

      <PlatformCharts
        queryTrend={queryTrend}
        documentUsage={documentUsage}
        requestBreakdown={requestBreakdown}
      />

      <GlassCard
        eyebrow="Timeline"
        title="Recent activity"
        description="A quick pulse on document, query, and request events."
      >
        <div className="timelineList">
          {recentActivity.map((item) => (
            <div key={item.id} className="timelineItem">
              <div className={`timelineDot timelineDot${item.kind[0].toUpperCase()}${item.kind.slice(1)}`} />
              <div>
                <strong>{item.title}</strong>
                <span>{item.kind}</span>
              </div>
              <time>
                {new Date(item.createdAt).toLocaleString([], {
                  month: "short",
                  day: "numeric",
                  hour: "numeric",
                  minute: "2-digit",
                })}
              </time>
            </div>
          ))}
        </div>
      </GlassCard>
    </div>
  );
}
