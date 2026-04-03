import { BarChart3, BriefcaseBusiness, Clock3, UsersRound } from "lucide-react";
import GlassCard from "../cards/GlassCard";
import PlatformCharts from "../charts/PlatformCharts";
import StatusBadge from "../ui/StatusBadge";

export default function HRInsights({
  requests,
  queryTrend,
  documentUsage,
  requestBreakdown,
  recentActivity,
}) {
  return (
    <div className="portalSectionStack">
      <div className="metricsGrid metricsGridCompact">
        <GlassCard eyebrow="Requests" title="Open queue" description="Service requests awaiting HR review">
          <div className="inlineMetric">
            <Clock3 size={18} />
            <strong>{requests.filter((request) => request.status !== "resolved").length}</strong>
            <span>Open items</span>
          </div>
        </GlassCard>
        <GlassCard eyebrow="Insights" title="Policy impact" description="What employees are asking most">
          <div className="inlineMetric">
            <BarChart3 size={18} />
            <strong>{queryTrend.reduce((sum, item) => sum + item.queries, 0)}</strong>
            <span>Total tracked questions</span>
          </div>
        </GlassCard>
        <GlassCard eyebrow="Adoption" title="Active teams" description="Requests and activity coverage">
          <div className="inlineMetric">
            <UsersRound size={18} />
            <strong>{Math.max(4, Math.min(18, recentActivity.length + 2))}</strong>
            <span>Teams engaging today</span>
          </div>
        </GlassCard>
        <GlassCard eyebrow="Reports" title="Executive ready" description="Summaries for HR reporting">
          <div className="inlineMetric">
            <BriefcaseBusiness size={18} />
            <strong>{requestBreakdown.reduce((sum, item) => sum + item.value, 0)}</strong>
            <span>Total requests tracked</span>
          </div>
        </GlassCard>
      </div>

      <PlatformCharts
        queryTrend={queryTrend}
        documentUsage={documentUsage}
        requestBreakdown={requestBreakdown}
      />

      <GlassCard
        eyebrow="Employee services"
        title="Live request board"
        description="A compact HR view of employee requests and current status."
      >
        <div className="requestBoard">
          {requests.map((request) => (
            <div key={request.id} className="requestBoardItem">
              <div>
                <strong>{request.subject}</strong>
                <p>{request.requester}</p>
              </div>
              <StatusBadge status={request.status === "resolved" ? "embedded" : "processing"}>
                {request.status}
              </StatusBadge>
            </div>
          ))}
        </div>
      </GlassCard>
    </div>
  );
}
