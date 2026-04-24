import { AudioLines, ChevronRight } from "lucide-react";

export default function VoiceAssistantLauncher({ onClick }) {
  return (
    <button
      type="button"
      className="voiceLauncherFab"
      onClick={onClick}
      aria-label="Open voice assistant"
    >
      <span className="voiceLauncherFabIcon">
        <AudioLines size={18} />
      </span>
      <span className="voiceLauncherFabLabel">
        <strong>Voice Assistant</strong>
        <span>Realtime conversation mode</span>
      </span>
      <ChevronRight size={16} />
    </button>
  );
}
