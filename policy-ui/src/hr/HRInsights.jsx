import { BarChart3, BriefcaseBusiness, Clock3, Search, UsersRound } from "lucide-react";
import GlassCard from "../cards/GlassCard";
import MetricCard from "../cards/MetricCard";
import PlatformCharts from "../charts/PlatformCharts";
import StatusBadge from "../ui/StatusBadge";
import EmptyState from "../ui/EmptyState";
import { useMemo, useState } from "react";

export default function HRInsights({
  requests,
  queryTrend,
  documentUsage,
  requestBreakdown,
  recentActivity,
}) {
  const [requestSearch, setRequestSearch] = useState("");

  const filteredRequests = useMemo(() => {
    if (!requestSearch.trim()) return requests;
    const q = requestSearch.toLowerCase();
    return requests.filter(
      (r) =>
        (r.subject || "").toLowerCase().includes(q) ||
        (r.requesterName || r.requester || "").toLowerCase().includes(q)
    );
  }, [requests, requestSearch]);

  const openCount = requests.filter((r) => r.status !== "resolved").length;
  const totalQueries = queryTrend.reduce((sum, item) => sum + item.queries, 0);
  const activeTeams = Math.max(4, Math.min(18, recentActivity.length + 2));
  const totalTracked = requestBreakdown.reduce((sum, item) => sum + item.value, 0);

  // Fake sparklines
  const makeSparkline = (base) =>
    Array.from({ length: 8 }, (_, i) =>
      Math.max(0, base + Math.round(Math.sin(i * 1.1) * (base * 0.3)))
    );

  return (
    <div className="portalSectionStack">
      {/* Metric cards */}
      <div className="metricsGrid">
        <MetricCard
          icon={Clock3}
          label="Open Requests"
          value={openCount}
          trend={openCount > 0 ? `${openCount} pending` : "All clear"}
          trendDir={openCount > 0 ? "down" : "up"}
          tone="teal"
          sparkline={makeSparkline(openCount)}
        />
        <MetricCard
          icon={BarChart3}
          label="Total Queries"
          value={totalQueries}
          trend="Tracked questions"
          trendDir="up"
          tone="blue"
          sparkline={makeSparkline(totalQueries)}
        />
        <MetricCard
          icon={UsersRound}
          label="Active Teams"
          value={activeTeams}
          trend="Teams engaging today"
          trendDir="up"
          tone="purple"
          sparkline={makeSparkline(activeTeams)}
        />
        <MetricCard
          icon={BriefcaseBusiness}
          label="Total Requests"
          value={totalTracked}
          trend="All time tracked"
          trendDir="up"
          tone="cyan"
          sparkline={makeSparkline(totalTracked)}
        />
      </div>

      {/* Charts */}
      <PlatformCharts
        queryTrend={queryTrend}
        documentUsage={documentUsage}
        requestBreakdown={requestBreakdown}
      />

      {/* Request board */}
      <GlassCard
        eyebrow="Employee services"
        title="Live request board"
        description="A compact HR view of employee requests and current status."
        actions={
          <label
            style={{
              display: "flex",
              alignItems: "center",
              gap: 8,
              padding: "5px 10px",
              borderRadius: "var(--radius-full)",
              border: "1px solid var(--border)",
              background: "rgba(148,163,184,0.06)",
              color: "var(--text-muted)",
            }}
          >
            <Search size={13} />
            <input
              type="text"
              placeholder="Search requests…"
              value={requestSearch}
              onChange={(e) => setRequestSearch(e.target.value)}
              style={{
                border: "none",
                background: "transparent",
                color: "var(--text)",
                fontSize: 13,
                width: 140,
              }}
            />
          </label>
        }
      >
        {filteredRequests.length === 0 ? (
          <EmptyState
            title="No requests found"
            description={requestSearch ? "No matches for your search." : "No employee requests yet."}
          />
        ) : (
          <div className="requestBoard">
            {filteredRequests.map((request) => {
              const displayName = request.requesterName || request.requester || "?";
              const initials = displayName.charAt(0).toUpperCase();
              const isResolved = request.status === "resolved";
              return (
                <div key={request.id} className="requestBoardItem">
                  <div className="requestBoardAvatar">{initials}</div>
                  <div className="requestBoardInfo">
                    <strong>{request.subject}</strong>
                    <p>{displayName}</p>
                  </div>
                  <StatusBadge status={isResolved ? "embedded" : "processing"}>
                    {request.status}
                  </StatusBadge>
                </div>
              );
            })}
          </div>
        )}
      </GlassCard>
    </div>
  );
}
