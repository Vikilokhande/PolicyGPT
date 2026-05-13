import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import useRealtimeSpeechRecognition from "./useRealtimeSpeechRecognition";
import {
  getVoiceAssistantErrorMessage,
  isVoiceAssistantAbortError,
  sendVoiceAssistantAudio,
  streamVoiceAssistantReply,
} from "../services/voiceAssistantService";
import {
  TRANSCRIPT_MIN_LENGTH,
  VOICE_ASSISTANT_STATES,
  VOICE_MODE_OPTIONS,
  VOICE_MODE_STORAGE_KEY,
} from "../voice/voiceAssistantState";

function canUseSpeechSynthesis() {
  return (
    typeof window !== "undefined" &&
    typeof window.speechSynthesis !== "undefined" &&
    typeof window.SpeechSynthesisUtterance !== "undefined"
  );
}

function canCaptureAudio() {
  return (
    typeof window !== "undefined" &&
    typeof window.MediaRecorder !== "undefined" &&
    Boolean(window.navigator?.mediaDevices?.getUserMedia)
  );
}

function resolveRecorderMimeType() {
  if (typeof window === "undefined" || typeof window.MediaRecorder === "undefined") {
    return "";
  }

  const candidates = [
    "audio/webm;codecs=opus",
    "audio/webm",
    "audio/mp4",
    "audio/ogg;codecs=opus",
  ];

  return (
    candidates.find((candidate) => window.MediaRecorder.isTypeSupported?.(candidate)) || ""
  );
}

function createConversationId() {
  return `voice-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
}

function createMessage(role, content = "", extra = {}) {
  return {
    id: `${role}-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
    role,
    content,
    ...extra,
  };
}

function cleanTranscript(value) {
  return String(value || "")
    .replace(/\s+/g, " ")
    .trim();
}

function normalizeTranscript(value) {
  return cleanTranscript(value)
    .toLowerCase()
    .replace(/[^\w\s]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function isMeaningfulTranscript(value) {
  return normalizeTranscript(value).replace(/\b(um|uh|hmm|like)\b/g, "").trim().length >= 2;
}

function isVoiceInfrastructureError(message) {
  const normalized = String(message || "").toLowerCase();
  return (
    normalized.includes("voice transcription is unavailable") ||
    normalized.includes("openai-whisper") ||
    normalized.includes("ffmpeg")
  );
}

function normalizeVoiceErrorMessage(message) {
  const rawMessage = String(message || "").trim();

  if (!rawMessage) {
    return "Voice service unavailable right now.";
  }

  if (
    rawMessage === "Transcription failed" ||
    isVoiceInfrastructureError(rawMessage)
  ) {
    return "Voice transcription failed. Try again.";
  }

  if (rawMessage === "Audio too small or empty") {
    return "Audio too small or empty.";
  }

  if (rawMessage === "No speech detected") {
    return "No speech detected. Please try again.";
  }

  return rawMessage;
}

function looksLikeSpeechEcho(transcript, spokenAnswer) {
  const normalizedTranscript = normalizeTranscript(transcript);
  const normalizedSpokenAnswer = normalizeTranscript(spokenAnswer);

  if (!normalizedTranscript || !normalizedSpokenAnswer) {
    return false;
  }

  if (normalizedSpokenAnswer.includes(normalizedTranscript)) {
    return true;
  }

  const transcriptWords = normalizedTranscript.split(" ").filter(Boolean);

  if (transcriptWords.length < 3) {
    return false;
  }

  const matchingWords = transcriptWords.filter((word) =>
    normalizedSpokenAnswer.includes(word)
  ).length;

  return matchingWords / transcriptWords.length >= 0.8;
}

function loadStoredMode() {
  if (typeof window === "undefined") {
    return "company";
  }

  const storedMode = window.localStorage.getItem(VOICE_MODE_STORAGE_KEY) || "";
  return VOICE_MODE_OPTIONS.some((option) => option.key === storedMode)
    ? storedMode
    : "company";
}

function pickPreferredVoice(voices) {
  if (!voices.length) {
    return null;
  }

  return (
    voices.find((voice) => voice.lang === "en-IN") ||
    voices.find((voice) => voice.lang?.startsWith("en-IN")) ||
    voices.find((voice) => voice.lang === "en-US") ||
    voices.find((voice) => voice.lang?.toLowerCase().startsWith("en")) ||
    voices[0]
  );
}

function resolveSpeechBoundary(remaining, forceFlush) {
  const sentenceMatch = /[.!?](?=\s|$)/.exec(remaining);

  if (sentenceMatch) {
    return sentenceMatch.index + 1;
  }

  const clauseMatch = /[,;:](?=\s)/.exec(remaining);

  if (clauseMatch && clauseMatch.index >= 24) {
    return clauseMatch.index + 1;
  }

  const softSlice = remaining.slice(0, 104);
  const newlineIndex = softSlice.indexOf("\n");

  if (newlineIndex >= 24) {
    return newlineIndex;
  }

  if (remaining.length >= 72) {
    const whitespaceIndex = softSlice.lastIndexOf(" ");

    if (whitespaceIndex >= 36) {
      return whitespaceIndex;
    }
  }

  if (forceFlush && remaining.trim()) {
    return remaining.length;
  }

  return -1;
}

function extractSpeechSegments(text, startIndex, forceFlush = false) {
  const segments = [];
  let cursor = startIndex;

  while (cursor < text.length) {
    while (cursor < text.length && /\s/.test(text[cursor])) {
      cursor += 1;
    }

    if (cursor >= text.length) {
      break;
    }

    const remaining = text.slice(cursor);
    const boundary = resolveSpeechBoundary(remaining, forceFlush);

    if (boundary < 0) {
      break;
    }

    const segment = remaining.slice(0, boundary).trim();

    if (segment) {
      segments.push(segment);
    }

    cursor += boundary;
  }

  return {
    segments,
    nextCursor: cursor,
  };
}

const TURN_COMMIT_DELAY_MS = 900;
const FINAL_TURN_COMMIT_DELAY_MS = 280;

export default function useContinuousVoiceAssistant({ token }) {
  const [messages, setMessages] = useState([]);
  const [mode, setModeState] = useState(loadStoredMode);
  const [assistantState, setAssistantState] = useState(VOICE_ASSISTANT_STATES.IDLE);
  const [statusMessage, setStatusMessage] = useState(
    "Start the assistant and speak naturally. Interrupt at any time."
  );
  const [isEnabled, setIsEnabled] = useState(false);
  const [toasts, setToasts] = useState([]);
  const speechSupported = useMemo(() => canUseSpeechSynthesis(), []);
  const audioCaptureSupported = useMemo(() => canCaptureAudio(), []);
  const modeRef = useRef(mode);
  const enabledRef = useRef(isEnabled);
  const stateRef = useRef(assistantState);
  const activeTurnRef = useRef(null);
  const activeRequestRef = useRef(null);
  const requestSequenceRef = useRef(0);
  const conversationIdRef = useRef(createConversationId());
  const lastSentRef = useRef("");
  const dispatchTimerRef = useRef(0);
  const turnCommitTimerRef = useRef(0);
  const recordStopTimerRef = useRef(0);
  const toastTimersRef = useRef([]);
  const voicesRef = useRef([]);
  const speechQueueRef = useRef([]);
  const speechCursorRef = useRef(0);
  const speechSessionRef = useRef(0);
  const activeUtteranceRef = useRef(null);
  const currentSpeakingTextRef = useRef("");
  const lastSpokenTextRef = useRef("");
  const mediaStreamRef = useRef(null);
  const mediaRecorderRef = useRef(null);
  const audioChunksRef = useRef([]);
  const pendingTranscriptRef = useRef("");
  const finalTranscriptRef = useRef("");

  useEffect(() => {
    modeRef.current = mode;

    if (typeof window !== "undefined") {
      window.localStorage.setItem(VOICE_MODE_STORAGE_KEY, mode);
    }
  }, [mode]);

  useEffect(() => {
    enabledRef.current = isEnabled;
  }, [isEnabled]);

  const transitionTo = useCallback((nextState, nextStatus) => {
    stateRef.current = nextState;
    setAssistantState(nextState);

    if (typeof nextStatus === "string") {
      setStatusMessage(nextStatus);
    }
  }, []);

  const pushToast = useCallback((message, tone = "error") => {
    const id = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;

    setToasts((current) => [...current, { id, message, tone }]);

    const timer = window.setTimeout(() => {
      setToasts((current) => current.filter((toast) => toast.id !== id));
    }, 3200);

    toastTimersRef.current.push(timer);
  }, []);

  const clearToastTimers = useCallback(() => {
    toastTimersRef.current.forEach((timer) => window.clearTimeout(timer));
    toastTimersRef.current = [];
  }, []);

  const clearPendingDispatch = useCallback(() => {
    window.clearTimeout(dispatchTimerRef.current);
    dispatchTimerRef.current = 0;
  }, []);

  const clearScheduledTurnCommit = useCallback(() => {
    window.clearTimeout(turnCommitTimerRef.current);
    turnCommitTimerRef.current = 0;
  }, []);

  const clearRecordStopTimer = useCallback(() => {
    window.clearTimeout(recordStopTimerRef.current);
    recordStopTimerRef.current = 0;
  }, []);

  const setAssistantEnabled = useCallback((enabled) => {
    enabledRef.current = enabled;
    setIsEnabled(enabled);
  }, []);

  const updateMessage = useCallback((messageId, updater) => {
    setMessages((current) =>
      current.map((message) =>
        message.id === messageId
          ? {
              ...message,
              ...(typeof updater === "function" ? updater(message) : updater),
            }
          : message
      )
    );
  }, []);

  const releaseMediaStream = useCallback(() => {
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((track) => track.stop());
      mediaStreamRef.current = null;
    }
  }, []);

  const ensureMediaStream = useCallback(async () => {
    if (mediaStreamRef.current) {
      return mediaStreamRef.current;
    }

    if (!audioCaptureSupported) {
      throw new Error("Audio capture is not available in this browser.");
    }

    const stream = await window.navigator.mediaDevices.getUserMedia({ audio: true });
    mediaStreamRef.current = stream;
    return stream;
  }, [audioCaptureSupported]);

  const stopAudioCapture = useCallback((discard = false) => {
    const recorder = mediaRecorderRef.current;

    if (!recorder) {
      audioChunksRef.current = [];
      return;
    }

    if (discard) {
      recorder.ondataavailable = null;
      recorder.onstop = null;
      audioChunksRef.current = [];
      mediaRecorderRef.current = null;
    }

    if (recorder.state === "inactive") {
      return;
    }

    try {
      recorder.stop();
    } catch {
      if (discard) {
        mediaRecorderRef.current = null;
      }
    }
  }, []);

  const scheduleTurnCommit = useCallback(
    (delayMs = TURN_COMMIT_DELAY_MS) => {
      clearScheduledTurnCommit();

      turnCommitTimerRef.current = window.setTimeout(() => {
        turnCommitTimerRef.current = 0;

        if (
          !enabledRef.current ||
          stateRef.current !== VOICE_ASSISTANT_STATES.LISTENING
        ) {
          return;
        }

        const recorder = mediaRecorderRef.current;

        if (!recorder || recorder.state !== "recording") {
          return;
        }

        setStatusMessage("Transcribing your request...");
        stopAudioCapture(false);
      }, delayMs);
    },
    [clearScheduledTurnCommit, stopAudioCapture]
  );

  const resetSpeechPipeline = useCallback(() => {
    speechSessionRef.current += 1;
    speechQueueRef.current = [];
    speechCursorRef.current = 0;
    activeUtteranceRef.current = null;
    currentSpeakingTextRef.current = "";
  }, []);

  const cancelActiveRequest = useCallback((reason = "superseded") => {
    const activeRequest = activeRequestRef.current;
    activeRequestRef.current = null;

    if (activeRequest?.controller && !activeRequest.controller.signal.aborted) {
      activeRequest.controller.abort(reason);
    }
  }, []);

  const stopSpeech = useCallback(() => {
    resetSpeechPipeline();

    if (speechSupported) {
      window.speechSynthesis.cancel();
    }
  }, [resetSpeechPipeline, speechSupported]);

  const finalizeInterruptedTurn = useCallback(() => {
    const activeTurn = activeTurnRef.current;

    if (!activeTurn) {
      return;
    }

    setMessages((current) =>
      current
        .flatMap((message) => {
          if (message.id !== activeTurn.assistantMessageId) {
            return [message];
          }

          return String(message.content || "").trim()
            ? [{ ...message, status: "interrupted" }]
            : [];
        })
    );

    activeTurnRef.current = null;
  }, []);

  const upsertActiveTurn = useCallback((question) => {
    const activeTurn = activeTurnRef.current;

    if (!activeTurn) {
      const userMessage = createMessage("user", question, {
        status: "complete",
        mode: modeRef.current,
      });
      const assistantMessage = createMessage("assistant", "", {
        status: "streaming",
        mode: modeRef.current,
      });

      activeTurnRef.current = {
        userMessageId: userMessage.id,
        assistantMessageId: assistantMessage.id,
        settled: false,
      };

      setMessages((current) => [...current, userMessage, assistantMessage]);
      return activeTurnRef.current;
    }

    activeTurn.settled = false;

    setMessages((current) =>
      current.map((message) => {
        if (message.id === activeTurn.userMessageId) {
          return {
            ...message,
            content: question,
            mode: modeRef.current,
            status: "complete",
          };
        }

        if (message.id === activeTurn.assistantMessageId) {
          return {
            ...message,
            content: "",
            mode: modeRef.current,
            status: "streaming",
          };
        }

        return message;
      })
    );

    return activeTurn;
  }, []);

  const pumpSpeechQueue = useCallback(() => {
    if (
      !speechSupported ||
      !enabledRef.current ||
      activeUtteranceRef.current ||
      speechQueueRef.current.length === 0
    ) {
      return;
    }

    const segment = speechQueueRef.current.shift();

    if (!segment) {
      return;
    }

    const sessionId = speechSessionRef.current;
    const utterance = new window.SpeechSynthesisUtterance(segment);
    const selectedVoice = pickPreferredVoice(voicesRef.current);

    if (selectedVoice) {
      utterance.voice = selectedVoice;
      utterance.lang = selectedVoice.lang;
    } else {
      utterance.lang = "en-IN";
    }

    utterance.rate = 1.03;
    utterance.pitch = 1;
    activeUtteranceRef.current = utterance;

    utterance.onstart = () => {
      if (sessionId !== speechSessionRef.current) {
        return;
      }

      currentSpeakingTextRef.current = segment;
      lastSpokenTextRef.current = segment;
    };

    const finalize = () => {
      if (sessionId !== speechSessionRef.current) {
        return;
      }

      activeUtteranceRef.current = null;
      currentSpeakingTextRef.current = "";

      if (speechQueueRef.current.length) {
        pumpSpeechQueue();
      }
    };

    utterance.onend = finalize;
    utterance.onerror = finalize;

    try {
      window.speechSynthesis.speak(utterance);
    } catch {
      activeUtteranceRef.current = null;
      finalize();
    }
  }, [speechSupported]);

  const queueSpeechFromText = useCallback(
    (text, { forceFlush = false } = {}) => {
      if (!speechSupported) {
        return;
      }

      const answer = String(text || "");

      if (!answer.trim()) {
        return;
      }

      const { segments, nextCursor } = extractSpeechSegments(
        answer,
        speechCursorRef.current,
        forceFlush
      );

      if (!segments.length) {
        return;
      }

      speechQueueRef.current.push(...segments);
      speechCursorRef.current = nextCursor;
      pumpSpeechQueue();
    },
    [pumpSpeechQueue, speechSupported]
  );

  // ── Streaming text path: use the recognized transcript directly ────
  // When browser speech recognition produces text, we bypass the audio
  // blob path and call the streaming /ask endpoint for real-time tokens.
  const submitTextQuery = useCallback(
    async (question) => {
      if (!enabledRef.current || !token || !question?.trim()) {
        return;
      }

      if (activeRequestRef.current) {
        cancelActiveRequest("superseded");
      }

      const activeTurn = upsertActiveTurn(question);
      const controller = new AbortController();
      const requestId = requestSequenceRef.current + 1;

      requestSequenceRef.current = requestId;
      activeRequestRef.current = {
        controller,
        requestId,
        assistantMessageId: activeTurn.assistantMessageId,
      };

      transitionTo(
        VOICE_ASSISTANT_STATES.PROCESSING,
        "Generating answer..."
      );

      try {
        const fullAnswer = await streamVoiceAssistantReply(
          {
            text: question,
            role: modeRef.current,
            conversationId: conversationIdRef.current,
          },
          token,
          {
            signal: controller.signal,
            onChunk: (partialAnswer) => {
              if (activeRequestRef.current?.requestId !== requestId) return;
              updateMessage(activeTurn.assistantMessageId, {
                content: partialAnswer,
                status: "streaming",
                mode: modeRef.current,
              });
              // Stream TTS as tokens arrive
              queueSpeechFromText(partialAnswer);
            },
          }
        );

        if (activeRequestRef.current?.requestId !== requestId) {
          return;
        }

        const safeAnswer = String(fullAnswer || "").trim();
        updateMessage(activeTurn.assistantMessageId, {
          content: safeAnswer || "No response received.",
          status: "complete",
          mode: modeRef.current,
        });

        // Flush remaining TTS
        queueSpeechFromText(safeAnswer, { forceFlush: true });
        activeTurn.settled = true;
        lastSentRef.current = "";

        transitionTo(
          VOICE_ASSISTANT_STATES.LISTENING,
          "Response ready. Listening for the next question..."
        );
      } catch (error) {
        if (isVoiceAssistantAbortError(error)) {
          transitionTo(VOICE_ASSISTANT_STATES.LISTENING, "Listening...");
          return;
        }

        const rawMessage = getVoiceAssistantErrorMessage(
          error,
          "Voice service unavailable right now."
        );
        const message = normalizeVoiceErrorMessage(rawMessage);

        updateMessage(activeTurn.assistantMessageId, {
          content: message,
          status: "error",
          mode: modeRef.current,
        });

        activeTurn.settled = true;
        transitionTo(VOICE_ASSISTANT_STATES.LISTENING, "Error occurred. Still listening...");
        pushToast(message, "error");
      } finally {
        if (activeRequestRef.current?.requestId === requestId) {
          activeRequestRef.current = null;
        }
      }
    },
    [
      cancelActiveRequest,
      pushToast,
      queueSpeechFromText,
      token,
      transitionTo,
      updateMessage,
      upsertActiveTurn,
    ]
  );

  const submitRecordedAudio = useCallback(
    async (audioBlob) => {
      if (!enabledRef.current || !token || !audioBlob?.size) {
        return;
      }

      if (activeRequestRef.current) {
        return;
      }

      const previewQuestion =
        cleanTranscript(finalTranscriptRef.current) ||
        cleanTranscript(pendingTranscriptRef.current) ||
        "Voice message";
      const normalizedPreview = normalizeTranscript(previewQuestion);

      if (
        normalizedPreview &&
        looksLikeSpeechEcho(
          previewQuestion,
          `${currentSpeakingTextRef.current} ${lastSpokenTextRef.current}`
        )
      ) {
        return;
      }

      const activeTurn = upsertActiveTurn(previewQuestion);
      const controller = new AbortController();
      const requestId = requestSequenceRef.current + 1;

      requestSequenceRef.current = requestId;
      activeRequestRef.current = {
        controller,
        requestId,
        assistantMessageId: activeTurn.assistantMessageId,
      };

      transitionTo(
        VOICE_ASSISTANT_STATES.PROCESSING,
        "Processing your request..."
      );

      try {
        const response = await sendVoiceAssistantAudio(
          {
            audioBlob,
            role: modeRef.current,
            conversationId: conversationIdRef.current,
          },
          token,
          {
            signal: controller.signal,
          }
        );

        if (activeRequestRef.current?.requestId !== requestId) {
          return;
        }

        const transcript =
          cleanTranscript(response?.transcript) || previewQuestion;
        const normalizedTranscriptValue = normalizeTranscript(transcript);

        if (
          !isMeaningfulTranscript(transcript) ||
          normalizedTranscriptValue.length <= TRANSCRIPT_MIN_LENGTH
        ) {
          throw new Error("No speech detected. Please try again.");
        }

        lastSentRef.current = normalizedTranscriptValue;

        updateMessage(activeTurn.userMessageId, {
          content: transcript,
          status: "complete",
          mode: modeRef.current,
        });

        const safeAnswer = cleanTranscript(response?.answer);

        if (!safeAnswer) {
          throw new Error("Voice request completed without an answer.");
        }

        updateMessage(activeTurn.assistantMessageId, {
          content: safeAnswer,
          status: "complete",
          mode: modeRef.current,
        });

        queueSpeechFromText(safeAnswer, { forceFlush: true });
        activeTurn.settled = true;

        // Auto-resume: transition to LISTENING and restart recording
        // after the response, instead of disabling the assistant.
        transitionTo(
          VOICE_ASSISTANT_STATES.LISTENING,
          "Response ready. Listening for the next question..."
        );
        // Start recording again after a brief pause for TTS to begin
        window.setTimeout(() => {
          if (enabledRef.current) {
            void startAudioCapture();
          }
        }, 600);
      } catch (error) {
        if (isVoiceAssistantAbortError(error)) {
          setAssistantEnabled(false);
          transitionTo(VOICE_ASSISTANT_STATES.IDLE, "Voice request stopped.");
          return;
        }

        const rawMessage = getVoiceAssistantErrorMessage(
          error,
          "Voice service unavailable right now."
        );
        const message = normalizeVoiceErrorMessage(rawMessage);

        updateMessage(activeTurn.assistantMessageId, {
          content: message,
          status: "error",
          mode: modeRef.current,
        });

        activeTurn.settled = true;
        setAssistantEnabled(false);
        transitionTo(VOICE_ASSISTANT_STATES.IDLE, "Voice failed. Tap to try again.");
        pushToast(message, "error");
      } finally {
        clearRecordStopTimer();
        clearScheduledTurnCommit();
        finalTranscriptRef.current = "";
        pendingTranscriptRef.current = "";

        if (activeRequestRef.current?.requestId === requestId) {
          activeRequestRef.current = null;
        }
      }
    },
    [
      clearRecordStopTimer,
      clearScheduledTurnCommit,
      pushToast,
      queueSpeechFromText,
      setAssistantEnabled,
      token,
      transitionTo,
      updateMessage,
      upsertActiveTurn,
    ]
  );

  const startAudioCapture = useCallback(async () => {
    if (!enabledRef.current || activeRequestRef.current) {
      return;
    }

    const existingRecorder = mediaRecorderRef.current;
    if (existingRecorder && existingRecorder.state === "recording") {
      return;
    }

    try {
      const stream = await ensureMediaStream();
      const mimeType = resolveRecorderMimeType();
      const recorder = mimeType
        ? new window.MediaRecorder(stream, { mimeType })
        : new window.MediaRecorder(stream);

      audioChunksRef.current = [];
      mediaRecorderRef.current = recorder;

      recorder.ondataavailable = (event) => {
        if (event.data?.size) {
          audioChunksRef.current.push(event.data);
        }
      };

      recorder.onstop = () => {
        clearRecordStopTimer();
        const recordedChunks = audioChunksRef.current.slice();
        audioChunksRef.current = [];
        mediaRecorderRef.current = null;

        if (!enabledRef.current || !recordedChunks.length) {
          setAssistantEnabled(false);
          transitionTo(
            VOICE_ASSISTANT_STATES.IDLE,
            "No audio captured. Tap to try again."
          );
          return;
        }

        const blobType = mimeType || recordedChunks[0]?.type || "audio/webm";
        const audioBlob = new Blob(recordedChunks, { type: blobType });

        if (!audioBlob.size) {
          setAssistantEnabled(false);
          transitionTo(
            VOICE_ASSISTANT_STATES.IDLE,
            "No audio captured. Tap to try again."
          );
          return;
        }

        void submitRecordedAudio(audioBlob);
      };

      recorder.start(250);
      clearRecordStopTimer();
      // Removed the 4-second hard recording cap.
      // The recording now continues until speech recognition's
      // onSpeechEnd fires, or the user taps stop.
    } catch (error) {
      const message = getVoiceAssistantErrorMessage(
        error,
        "Microphone access is unavailable."
      );
      setAssistantEnabled(false);
      transitionTo(VOICE_ASSISTANT_STATES.IDLE, message);
      pushToast(message, "error");
    }
  }, [
    clearRecordStopTimer,
    ensureMediaStream,
    pushToast,
    setAssistantEnabled,
    submitRecordedAudio,
    transitionTo,
  ]);

  const handleTranscriptCandidate = useCallback(
    ({ transcript, isFinal }) => {
      const question = cleanTranscript(transcript);
      const normalizedQuestion = normalizeTranscript(question);

      if (!enabledRef.current) {
        return;
      }

      if (
        !isMeaningfulTranscript(question) ||
        normalizedQuestion.length <= TRANSCRIPT_MIN_LENGTH
      ) {
        return;
      }

      if (
        looksLikeSpeechEcho(
          question,
          `${currentSpeakingTextRef.current} ${lastSpokenTextRef.current}`
        )
      ) {
        return;
      }

      if (normalizedQuestion === lastSentRef.current) {
        return;
      }

      pendingTranscriptRef.current = question;

      if (
        stateRef.current === VOICE_ASSISTANT_STATES.LISTENING &&
        mediaRecorderRef.current?.state === "recording"
      ) {
        scheduleTurnCommit(
          isFinal ? FINAL_TURN_COMMIT_DELAY_MS : TURN_COMMIT_DELAY_MS
        );
      }

      if (isFinal) {
        finalTranscriptRef.current = question;
        // When browser speech recognition produces a final transcript,
        // use the streaming text path directly for real-time response.
        if (
          recognitionSupported &&
          isMeaningfulTranscript(question) &&
          normalizedQuestion.length > TRANSCRIPT_MIN_LENGTH
        ) {
          lastSentRef.current = normalizedQuestion;
          stopSpeech();
          finalizeInterruptedTurn();
          void submitTextQuery(question);
        }
      }
    },
    [finalizeInterruptedTurn, recognitionSupported, scheduleTurnCommit, stopSpeech, submitTextQuery]
  );

  const handleSpeechStart = useCallback(() => {
    clearPendingDispatch();
    clearScheduledTurnCommit();
    lastSentRef.current = "";

    if (!enabledRef.current) {
      return;
    }

    if (
      stateRef.current === VOICE_ASSISTANT_STATES.SPEAKING ||
      stateRef.current === VOICE_ASSISTANT_STATES.THINKING
    ) {
      cancelActiveRequest("user-interrupt");
      stopSpeech();
      finalizeInterruptedTurn();
    } else if (activeTurnRef.current?.settled) {
      activeTurnRef.current = null;
    }

    transitionTo(VOICE_ASSISTANT_STATES.LISTENING, "Listening...");
    void startAudioCapture();
  }, [
    cancelActiveRequest,
    clearPendingDispatch,
    clearScheduledTurnCommit,
    finalizeInterruptedTurn,
    startAudioCapture,
    stopSpeech,
    transitionTo,
  ]);

  const handleSpeechEnd = useCallback(() => {
    if (
      enabledRef.current &&
      stateRef.current === VOICE_ASSISTANT_STATES.LISTENING
    ) {
      scheduleTurnCommit(
        finalTranscriptRef.current
          ? FINAL_TURN_COMMIT_DELAY_MS
          : TURN_COMMIT_DELAY_MS
      );
    }
  }, [scheduleTurnCommit]);

  const handleRecognitionError = useCallback(
    (event) => {
      const errorCode = String(event?.error || "").toLowerCase();

      if (
        errorCode === "not-allowed" ||
        errorCode === "service-not-allowed" ||
        errorCode === "unsupported"
      ) {
        clearPendingDispatch();
        clearScheduledTurnCommit();
        cancelActiveRequest("recognition-unavailable");
        stopSpeech();
        stopAudioCapture(true);
        releaseMediaStream();
        setAssistantEnabled(false);
        transitionTo(
          VOICE_ASSISTANT_STATES.IDLE,
          errorCode === "unsupported"
            ? "Speech recognition is not available in this browser."
            : "Microphone permission was denied."
        );
        pushToast(
          errorCode === "unsupported"
            ? "Speech recognition is not available in this browser."
            : "Microphone permission was denied.",
          "error"
        );
        return;
      }

      if (errorCode === "audio-capture") {
        stopAudioCapture(true);
        releaseMediaStream();
        setAssistantEnabled(false);
        transitionTo(
          VOICE_ASSISTANT_STATES.IDLE,
          "Microphone access is unavailable."
        );
        pushToast("Microphone access is unavailable.", "error");
        return;
      }

      if (errorCode === "no-speech") {
        if (enabledRef.current) {
          transitionTo(VOICE_ASSISTANT_STATES.LISTENING, "Listening...");
        }
        return;
      }

      if (enabledRef.current) {
        transitionTo(
          VOICE_ASSISTANT_STATES.LISTENING,
          "Voice input dropped. Listening again..."
        );
      }
    },
    [
      cancelActiveRequest,
      clearPendingDispatch,
      clearScheduledTurnCommit,
      pushToast,
      releaseMediaStream,
      setAssistantEnabled,
      stopAudioCapture,
      stopSpeech,
      transitionTo,
    ]
  );

  const {
    interimTranscript,
    recognitionSupported,
  } = useRealtimeSpeechRecognition({
    enabled: isEnabled,
    onSpeechStart: handleSpeechStart,
    onSpeechEnd: handleSpeechEnd,
    onTranscriptCandidate: handleTranscriptCandidate,
    onError: handleRecognitionError,
  });

  const primeVoices = useCallback(() => {
    if (!speechSupported) {
      return;
    }

    voicesRef.current = window.speechSynthesis.getVoices();
  }, [speechSupported]);

  const startAssistant = useCallback(async () => {
    if (!token) {
      pushToast("Please sign in to use the voice assistant.", "error");
      return;
    }

    if (!audioCaptureSupported) {
      pushToast("Voice input is not available in this browser.", "error");
      return;
    }

    if (stateRef.current !== VOICE_ASSISTANT_STATES.IDLE) {
      return;
    }

    try {
      await ensureMediaStream();
    } catch (error) {
      const message = getVoiceAssistantErrorMessage(
        error,
        "Microphone access is unavailable."
      );
      pushToast(message, "error");
      return;
    }

    lastSentRef.current = "";
    pendingTranscriptRef.current = "";
    finalTranscriptRef.current = "";
    activeTurnRef.current = null;
    setAssistantEnabled(true);
    transitionTo(
      VOICE_ASSISTANT_STATES.LISTENING,
      "Listening. Recording your question now."
    );
    primeVoices();
    void startAudioCapture();
  }, [
    audioCaptureSupported,
    ensureMediaStream,
    primeVoices,
    pushToast,
    setAssistantEnabled,
    startAudioCapture,
    token,
    transitionTo,
  ]);

  const stopAssistant = useCallback(() => {
    clearPendingDispatch();
    clearScheduledTurnCommit();
    clearRecordStopTimer();
    cancelActiveRequest("assistant-paused");
    stopSpeech();
    stopAudioCapture(true);
    releaseMediaStream();
    lastSentRef.current = "";
    pendingTranscriptRef.current = "";
    finalTranscriptRef.current = "";
    activeTurnRef.current = null;
    setAssistantEnabled(false);
    transitionTo(VOICE_ASSISTANT_STATES.IDLE, "Assistant paused.");
  }, [
    cancelActiveRequest,
    clearPendingDispatch,
    clearRecordStopTimer,
    clearScheduledTurnCommit,
    releaseMediaStream,
    setAssistantEnabled,
    stopAudioCapture,
    stopSpeech,
    transitionTo,
  ]);

  const toggleAssistant = useCallback(() => {
    if (enabledRef.current) {
      stopAssistant();
      return;
    }

    void startAssistant();
  }, [startAssistant, stopAssistant]);

  const clearConversation = useCallback(() => {
    clearPendingDispatch();
    clearScheduledTurnCommit();
    clearRecordStopTimer();
    cancelActiveRequest("conversation-reset");
    stopSpeech();
    stopAudioCapture(true);
    activeTurnRef.current = null;
    lastSentRef.current = "";
    pendingTranscriptRef.current = "";
    finalTranscriptRef.current = "";
    conversationIdRef.current = createConversationId();
    setAssistantEnabled(false);
    setMessages([]);
    transitionTo(VOICE_ASSISTANT_STATES.IDLE, "Assistant paused.");
  }, [
    cancelActiveRequest,
    clearPendingDispatch,
    clearRecordStopTimer,
    clearScheduledTurnCommit,
    setAssistantEnabled,
    stopAudioCapture,
    stopSpeech,
    transitionTo,
  ]);

  const setMode = useCallback((nextMode) => {
    const normalizedMode = VOICE_MODE_OPTIONS.some(
      (option) => option.key === nextMode
    )
      ? nextMode
      : "company";

    setModeState(normalizedMode);
  }, []);

  useEffect(() => {
    if (!speechSupported) {
      return undefined;
    }

    const synthesis = window.speechSynthesis;
    const handleVoicesChanged = () => {
      primeVoices();
    };
    const previousHandler = synthesis.onvoiceschanged;

    primeVoices();
    synthesis.onvoiceschanged = handleVoicesChanged;

    return () => {
      if (synthesis.onvoiceschanged === handleVoicesChanged) {
        synthesis.onvoiceschanged = previousHandler || null;
      }
    };
  }, [primeVoices, speechSupported]);

  useEffect(() => {
    return () => {
      clearPendingDispatch();
      clearScheduledTurnCommit();
      clearRecordStopTimer();
      clearToastTimers();
      cancelActiveRequest("assistant-unmounted");
      stopSpeech();
      stopAudioCapture(true);
      releaseMediaStream();
    };
  }, [
    cancelActiveRequest,
    clearPendingDispatch,
    clearRecordStopTimer,
    clearScheduledTurnCommit,
    clearToastTimers,
    releaseMediaStream,
    stopAudioCapture,
    stopSpeech,
  ]);

  const isListening = assistantState === VOICE_ASSISTANT_STATES.LISTENING;
  const isProcessing = assistantState === VOICE_ASSISTANT_STATES.PROCESSING;
  const isSpeaking = false;

  return {
    clearConversation,
    interimTranscript,
    isEnabled,
    isListening,
    isProcessing,
    isSpeaking,
    messages,
    mode,
    modeOptions: VOICE_MODE_OPTIONS,
    phase: assistantState,
    recognitionSupported: audioCaptureSupported || recognitionSupported,
    speechSupported,
    statusMessage,
    toasts,
    setMode,
    startAssistant,
    stopAssistant,
    toggleAssistant,
    states: VOICE_ASSISTANT_STATES,
  };
}
