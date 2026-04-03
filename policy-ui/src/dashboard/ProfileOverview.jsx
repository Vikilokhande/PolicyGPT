import { Clock3, Files, MessageSquareMore, ShieldUser } from "lucide-react";
import GlassCard from "../cards/GlassCard";

export default function ProfileOverview({
  user,
  queryCount,
  documentCount,
  lastActivity,
}) {
  return (
    <div className="portalSplitLayout">
      <GlassCard
        eyebrow="Profile"
        title={user?.name || user?.username}
        description="Enterprise Document Intelligence Platform"
      >
        <div className="profileStats">
          <div className="profileStat">
            <ShieldUser size={18} />
            <div>
              <strong>{user?.role || "employee"}</strong>
              <span>Role</span>
            </div>
          </div>
          <div className="profileStat">
            <MessageSquareMore size={18} />
            <div>
              <strong>{queryCount}</strong>
              <span>Queries asked</span>
            </div>
          </div>
          <div className="profileStat">
            <Files size={18} />
            <div>
              <strong>{documentCount}</strong>
              <span>Documents uploaded</span>
            </div>
          </div>
          <div className="profileStat">
            <Clock3 size={18} />
            <div>
              <strong>{lastActivity}</strong>
              <span>Last activity</span>
            </div>
          </div>
        </div>
      </GlassCard>
    </div>
  );
}
