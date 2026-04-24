import {
  Activity,
  AudioLines,
  Bot,
  LoaderCircle,
  Mic,
  MicOff,
  RotateCcw,
  Volume2,
} from "lucide-react";
import useContinuousVoiceAssistant from "../hooks/useContinuousVoiceAssistant";

function stateLabel(state) {
  switch (state) {
    case "LISTENING":
      return "Listening";
    case "THINKING":
      return "Thinking";
    case "SPEAKING":
      return "Speaking";
    default:
      return "Paused";
  }
}

export default function FloatingVoiceAssistant({ token }) {
  const {
    clearConversation,
    interimTranscript,
    isEnabled,
    isListening,
    isProcessing,
    isSpeaking,
    messages,
    mode,
    modeOptions,
    phase,
    recognitionSupported,
    speechSupported,
    statusMessage,
    toasts,
    setMode,
    toggleAssistant,
  } = useContinuousVoiceAssistant({ token });

  return (
    <>
      <section className="voiceCommandDeck">
        <div className="voiceCommandDeckGlow" aria-hidden="true" />

        <div className="voiceCommandDeckHeader">
          <div>
            <div className="voiceCommandBadge">
              <AudioLines size={14} />
              <span>DockTalk Realtime Voice</span>
            </div>
            <h2>Voice Assistant</h2>
            <p>
              Continuous microphone mode, early request dispatch, instant interruption, and
              role-aware answers on the existing backend flow.
            </p>
          </div>

          <div className="voiceSignalCluster">
            <span className={`voiceSignalPill voiceSignalPill${isEnabled ? "Live" : "Idle"}`}>
              <Activity size={14} />
              <span>{stateLabel(phase)}</span>
            </span>
            <span className="voiceSignalPill">
              {speechSupported ? <Volume2 size={14} /> : <MicOff size={14} />}
              <span>{speechSupported ? "Voice replies on" : "Voice replies off"}</span>
            </span>
          </div>
        </div>

        <div className="voiceModeRail">
          {modeOptions.map((option) => (
            <button
              key={option.key}
              type="button"
              className={`voiceModeChip ${mode === option.key ? "voiceModeChipActive" : ""}`}
              onClick={() => setMode(option.key)}
            >
              {option.label}
            </button>
          ))}
        </div>

        <div className="voiceTranscriptPanel">
          <div className="voiceTranscriptHeader">
            <strong>Live transcript</strong>
            <button type="button" className="ghostButton" onClick={clearConversation}>
              <RotateCcw size={15} />
              <span>Reset</span>
            </button>
          </div>

          <div className="voiceTranscriptScroller">
            {messages.length === 0 ? (
              <div className="voiceTranscriptEmpty">
                <div className="voiceTranscriptEmptyIcon">
                  <Bot size={22} />
                </div>
                <h3>Realtime assistant</h3>
                <p>
                  Start the mic once, speak naturally, and interrupt whenever you want.
                  Personal, Company, and Hybrid routing stay on the existing system modes.
                </p>
              </div>
            ) : (
              messages.map((message) => (
                <article
                  key={message.id}
                  className={`voiceBubble voiceBubble${message.role === "user" ? "User" : "Assistant"}`}
                >
                  <div className="voiceBubbleMeta">
                    <strong>{message.role === "user" ? "You" : "DockTalk"}</strong>
                    <span>{message.mode || mode}</span>
                  </div>
                  <p>{message.content}</p>
                </article>
              ))
            )}

            {interimTranscript ? (
              <div className="voiceInterimBubble">
                <Mic size={14} />
                <span>{interimTranscript}</span>
              </div>
            ) : null}
          </div>
        </div>

        <div className="voiceStatusStrip">
          <div>
            <strong>{stateLabel(phase)}</strong>
            <span>{statusMessage}</span>
          </div>
          <div className="voiceCapabilityGrid">
            <span className={`voiceCapabilityPill ${recognitionSupported ? "" : "voiceCapabilityPillMuted"}`}>
              {recognitionSupported ? "Mic ready" : "Mic unavailable"}
            </span>
            <span className={`voiceCapabilityPill ${speechSupported ? "" : "voiceCapabilityPillMuted"}`}>
              {speechSupported ? "Speech ready" : "Speech unavailable"}
            </span>
          </div>
        </div>
      </section>

      <button
        type="button"
        className={`voiceFloatingOrb ${isEnabled ? "voiceFloatingOrbActive" : ""} ${isListening ? "voiceFloatingOrbListening" : ""} ${isProcessing ? "voiceFloatingOrbProcessing" : ""}`}
        onClick={toggleAssistant}
        aria-label={isEnabled ? "Pause voice assistant" : "Start voice assistant"}
      >
        <span className="voiceFloatingOrbCore">
          {isProcessing ? <LoaderCircle size={26} className="voiceOrbSpinner" /> : <AudioLines size={24} />}
        </span>
        <span className="voiceFloatingOrbLabel">
          <strong>{isEnabled ? stateLabel(phase) : "Start voice"}</strong>
          <span>
            {isEnabled
              ? isSpeaking
                ? "Speak now to interrupt"
                : "Continuous live conversation"
              : "Continuous realtime mode"}
          </span>
        </span>
      </button>

      {toasts.length ? (
        <div className="toastStack">
          {toasts.map((toast) => (
            <div
              key={toast.id}
              className={`toastItem ${toast.tone === "success" ? "toastItemSuccess" : "toastItemError"}`}
            >
              {toast.message}
            </div>
          ))}
        </div>
      ) : null}
    </>
  );
}
