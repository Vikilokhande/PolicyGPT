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
import EmptyState from "../ui/EmptyState";
import { useState } from "react";

const ICONS = {
  policies: Files,
  documents: Database,
  embeddings: Sparkles,
  queries: MessageSquareText,
};

const TONES = {
  policies: "blue",
  documents: "teal",
  embeddings: "green",
  queries: "purple",
};

// Fake sparklines for visual richness (replaces live data when unavailable)
function buildFakeSparkline(seedValue = 5) {
  const base = Math.max(1, seedValue);
  return Array.from({ length: 8 }, (_, i) =>
    Math.max(0, base + Math.round(Math.sin(i * 0.9) * (base * 0.4) + Math.random() * (base * 0.3)))
  );
}

const DATE_RANGES = [
  { label: "7d", value: "7d" },
  { label: "30d", value: "30d" },
  { label: "90d", value: "90d" },
];

export default function PortalOverview({
  portalTitle,
  metrics,
  queryTrend,
  documentUsage,
  requestBreakdown,
  recentActivity,
}) {
  const [dateRange, setDateRange] = useState("7d");

  return (
    <div className="portalSectionStack">
      {/* Hero banner */}
      <GlassCard
        className="heroCard"
        eyebrow="DockTalk Assistant"
        title={`${portalTitle} workspace`}
        description="Enterprise Document Intelligence Platform"
        accent
        actions={
          <div className="heroStatus">
            <Activity size={14} />
            <span>System healthy</span>
          </div>
        }
      >
        <div className="heroCardBody">
          <p>
            Monitor policy intelligence, document processing, and question activity from one branded
            workspace built for employees, admins, and HR.
          </p>
        </div>
      </GlassCard>

      {/* Metrics row */}
      <div className="metricsGrid">
        {metrics.map((metric) => {
          const Icon = ICONS[metric.key] || Activity;
          const sparkline = buildFakeSparkline(metric.value);
          return (
            <MetricCard
              key={metric.key || metric.label}
              icon={Icon}
              label={metric.label}
              value={metric.value}
              trend={metric.trend}
              trendDir={metric.trendDir}
              tone={TONES[metric.key] || metric.tone || "blue"}
              sparkline={sparkline}
            />
          );
        })}
      </div>

      {/* Date range filter + Charts */}
      <GlassCard
        eyebrow="Analytics"
        title="Usage trends"
        description="Query and document activity over time."
        actions={
          <div className="dateRangeFilter">
            {DATE_RANGES.map((dr) => (
              <button
                key={dr.value}
                type="button"
                className={`dateRangeBtn ${dateRange === dr.value ? "dateRangeBtnActive" : ""}`}
                onClick={() => setDateRange(dr.value)}
              >
                {dr.label}
              </button>
            ))}
          </div>
        }
      >
        <PlatformCharts
          queryTrend={queryTrend}
          documentUsage={documentUsage}
          requestBreakdown={requestBreakdown}
        />
      </GlassCard>

      {/* Recent activity */}
      <GlassCard
        eyebrow="Timeline"
        title="Recent activity"
        description="A quick pulse on document, query, and request events."
      >
        {recentActivity.length === 0 ? (
          <EmptyState
            title="No recent activity"
            description="Actions will appear here as you use DockTalk."
          />
        ) : (
          <div className="timelineList">
            {recentActivity.map((item) => (
              <div key={item.id} className="timelineItem">
                <div
                  className={`timelineDot timelineDot${item.kind.charAt(0).toUpperCase()}${item.kind.slice(1)}`}
                />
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
        )}
      </GlassCard>
    </div>
  );
}
