export const VOICE_ASSISTANT_STATES = Object.freeze({
  IDLE: "IDLE",
  LISTENING: "LISTENING",
  PROCESSING: "PROCESSING",
  THINKING: "PROCESSING",
  SPEAKING: "SPEAKING",
});

export const VOICE_MODE_STORAGE_KEY = "docktalk-voice-mode";

export const VOICE_MODE_OPTIONS = [
  { key: "personal", label: "Personal" },
  { key: "company", label: "Company" },
  { key: "hybrid", label: "Hybrid" },
];

export const STREAM_STATUS_LABELS = Object.freeze({
  searching: "Searching the right documents...",
  understanding: "Understanding your question...",
  generating: "Generating the answer...",
  verifying: "Verifying the final response...",
});

export const TRANSCRIPT_MIN_LENGTH = 6;
export const REQUEST_DEBOUNCE_MS = 160;
export const INTERIM_CONFIDENCE_THRESHOLD = 0.6;
