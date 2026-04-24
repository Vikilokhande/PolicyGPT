import { ArrowLeft, Sparkles, Waves } from "lucide-react";
import { useMemo } from "react";
import { useNavigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext";
import { getDashboardPath } from "../utils/roles";
import FloatingVoiceAssistant from "../voice/FloatingVoiceAssistant";

export default function VoiceAssistantPage() {
  const navigate = useNavigate();
  const { token, user } = useAuth();
  const dashboardPath = useMemo(() => getDashboardPath(user?.role), [user?.role]);

  return (
    <div className="voiceExperiencePage">
      <div className="voiceExperienceBackdrop" aria-hidden="true" />

      <button
        type="button"
        className="ghostButton voiceBackButton"
        onClick={() => navigate(dashboardPath)}
      >
        <ArrowLeft size={16} />
        <span>Back to workspace</span>
      </button>

      <section className="voiceExperienceHero">
        <div className="voiceExperienceCopy">
          <div className="voiceExperienceBadge">
            <Sparkles size={14} />
            <span>DockTalk realtime voice</span>
          </div>
          <h1>Start once. Speak naturally. Interrupt instantly.</h1>
          <p>
            The frontend now dispatches stable speech early, cancels stale requests, keeps
            Personal, Company, and Hybrid routing on the existing backend path, and starts
            spoken replies as soon as enough answer text arrives.
          </p>
        </div>

        <div className="voiceExperienceCards">
          <article className="voiceExperienceCard">
            <Waves size={18} />
            <div>
              <strong>Interrupt driven</strong>
              <span>Talk over the assistant at any point and it immediately gives the floor back.</span>
            </div>
          </article>
          <article className="voiceExperienceCard">
            <Sparkles size={18} />
            <div>
              <strong>Continuous loop</strong>
              <span>After every answer, it stays ready for the next follow-up without another button press.</span>
            </div>
          </article>
        </div>
      </section>

      <FloatingVoiceAssistant token={token} />
    </div>
  );
}
