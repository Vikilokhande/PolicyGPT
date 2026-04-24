import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import useRealtimeSpeechRecognition from "./useRealtimeSpeechRecognition";
import {
  getVoiceAssistantErrorMessage,
  isVoiceAssistantAbortError,
  streamVoiceAssistantReply,
} from "../services/voiceAssistantService";
import {
  INTERIM_CONFIDENCE_THRESHOLD,
  REQUEST_DEBOUNCE_MS,
  STREAM_STATUS_LABELS,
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
  const modeRef = useRef(mode);
  const enabledRef = useRef(isEnabled);
  const stateRef = useRef(assistantState);
  const activeTurnRef = useRef(null);
  const activeRequestRef = useRef(null);
  const requestSequenceRef = useRef(0);
  const conversationIdRef = useRef(createConversationId());
  const lastSentRef = useRef("");
  const dispatchTimerRef = useRef(0);
  const toastTimersRef = useRef([]);
  const voicesRef = useRef([]);
  const speechQueueRef = useRef([]);
  const speechCursorRef = useRef(0);
  const speechSessionRef = useRef(0);
  const activeUtteranceRef = useRef(null);
  const currentSpeakingTextRef = useRef("");
  const lastSpokenTextRef = useRef("");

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
      transitionTo(VOICE_ASSISTANT_STATES.SPEAKING, "Speaking...");
    };

    const finalize = () => {
      if (sessionId !== speechSessionRef.current) {
        return;
      }

      activeUtteranceRef.current = null;
      currentSpeakingTextRef.current = "";

      if (speechQueueRef.current.length) {
        pumpSpeechQueue();
        return;
      }

      if (activeRequestRef.current) {
        transitionTo(VOICE_ASSISTANT_STATES.THINKING, "Finishing the response...");
        return;
      }

      transitionTo(
        enabledRef.current
          ? VOICE_ASSISTANT_STATES.LISTENING
          : VOICE_ASSISTANT_STATES.IDLE,
        enabledRef.current
          ? "Listening. Ask the next question whenever you're ready."
          : "Assistant paused."
      );
    };

    utterance.onend = finalize;
    utterance.onerror = finalize;

    try {
      window.speechSynthesis.speak(utterance);
    } catch {
      activeUtteranceRef.current = null;
      finalize();
    }
  }, [speechSupported, transitionTo]);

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

  const dispatchTranscript = useCallback(
    async (spokenText, { isFinal = false } = {}) => {
      const question = cleanTranscript(spokenText);
      const normalizedQuestion = normalizeTranscript(question);

      if (!enabledRef.current || !token) {
        return;
      }

      if (
        !isMeaningfulTranscript(question) ||
        normalizedQuestion.length <= TRANSCRIPT_MIN_LENGTH
      ) {
        return;
      }

      if (normalizedQuestion === lastSentRef.current) {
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

      clearPendingDispatch();
      cancelActiveRequest("superseded");
      stopSpeech();

      const activeTurn = upsertActiveTurn(question);
      const controller = new AbortController();
      const requestId = requestSequenceRef.current + 1;

      requestSequenceRef.current = requestId;
      lastSentRef.current = normalizedQuestion;
      activeRequestRef.current = {
        controller,
        requestId,
        assistantMessageId: activeTurn.assistantMessageId,
      };

      transitionTo(
        VOICE_ASSISTANT_STATES.THINKING,
        isFinal ? "Finalizing your request..." : "Thinking..."
      );

      try {
        const finalAnswer = await streamVoiceAssistantReply(
          {
            text: question,
            role: modeRef.current,
            conversationId: conversationIdRef.current,
          },
          token,
          {
            signal: controller.signal,
            onChunk: (partialAnswer) => {
              if (activeRequestRef.current?.requestId !== requestId) {
                return;
              }

              updateMessage(activeTurn.assistantMessageId, {
                content: partialAnswer,
                status: "streaming",
                mode: modeRef.current,
              });

              queueSpeechFromText(partialAnswer);

              if (
                stateRef.current === VOICE_ASSISTANT_STATES.THINKING &&
                !activeUtteranceRef.current
              ) {
                setStatusMessage("Answer incoming...");
              }
            },
            onEvent: (event) => {
              if (
                activeRequestRef.current?.requestId !== requestId ||
                stateRef.current !== VOICE_ASSISTANT_STATES.THINKING ||
                event?.type !== "status"
              ) {
                return;
              }

              setStatusMessage(
                STREAM_STATUS_LABELS[event.status] || "Thinking..."
              );
            },
          }
        );

        if (activeRequestRef.current?.requestId !== requestId) {
          return;
        }

        const safeAnswer =
          cleanTranscript(finalAnswer) ||
          "I'm still listening. Could you repeat that?";

        updateMessage(activeTurn.assistantMessageId, {
          content: safeAnswer,
          status: "complete",
          mode: modeRef.current,
        });

        queueSpeechFromText(safeAnswer, { forceFlush: true });
        activeTurn.settled = true;

        if (
          !speechSupported ||
          (!activeUtteranceRef.current && speechQueueRef.current.length === 0)
        ) {
          transitionTo(
            VOICE_ASSISTANT_STATES.LISTENING,
            "Listening. Ask the next question whenever you're ready."
          );
        }
      } catch (error) {
        if (isVoiceAssistantAbortError(error)) {
          return;
        }

        const message = getVoiceAssistantErrorMessage(
          error,
          "Voice service unavailable right now."
        );

        updateMessage(activeTurn.assistantMessageId, {
          content: message,
          status: "error",
          mode: modeRef.current,
        });

        activeTurn.settled = true;
        transitionTo(
          VOICE_ASSISTANT_STATES.LISTENING,
          "Listening. Ask again whenever you're ready."
        );
        pushToast(message, "error");
      } finally {
        if (activeRequestRef.current?.requestId === requestId) {
          activeRequestRef.current = null;
        }
      }
    },
    [
      cancelActiveRequest,
      clearPendingDispatch,
      pushToast,
      queueSpeechFromText,
      speechSupported,
      stopSpeech,
      token,
      transitionTo,
      updateMessage,
      upsertActiveTurn,
    ]
  );

  const handleTranscriptCandidate = useCallback(
    ({ transcript, confidence, isFinal }) => {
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

      if (isFinal) {
        void dispatchTranscript(question, { isFinal: true });
        return;
      }

      if (confidence < INTERIM_CONFIDENCE_THRESHOLD) {
        return;
      }

      clearPendingDispatch();

      dispatchTimerRef.current = window.setTimeout(() => {
        void dispatchTranscript(question, { isFinal: false });
      }, REQUEST_DEBOUNCE_MS);
    },
    [clearPendingDispatch, dispatchTranscript]
  );

  const handleSpeechStart = useCallback(() => {
    clearPendingDispatch();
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
  }, [
    cancelActiveRequest,
    clearPendingDispatch,
    finalizeInterruptedTurn,
    stopSpeech,
    transitionTo,
  ]);

  const handleSpeechEnd = useCallback(() => {
    if (
      enabledRef.current &&
      stateRef.current === VOICE_ASSISTANT_STATES.LISTENING
    ) {
      setStatusMessage("Processing live transcript...");
    }
  }, []);

  const handleRecognitionError = useCallback(
    (event) => {
      const errorCode = String(event?.error || "").toLowerCase();

      if (
        errorCode === "not-allowed" ||
        errorCode === "service-not-allowed" ||
        errorCode === "unsupported"
      ) {
        clearPendingDispatch();
        cancelActiveRequest("recognition-unavailable");
        stopSpeech();
        setIsEnabled(false);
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
        setIsEnabled(false);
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
      pushToast,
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

  const startAssistant = useCallback(() => {
    if (!token) {
      pushToast("Please sign in to use the voice assistant.", "error");
      return;
    }

    if (!recognitionSupported) {
      pushToast("Speech recognition is not available in this browser.", "error");
      return;
    }

    lastSentRef.current = "";
    activeTurnRef.current = null;
    setIsEnabled(true);
    transitionTo(
      VOICE_ASSISTANT_STATES.LISTENING,
      "Listening. Speak naturally and interrupt at any time."
    );
    primeVoices();
  }, [primeVoices, pushToast, recognitionSupported, token, transitionTo]);

  const stopAssistant = useCallback(() => {
    clearPendingDispatch();
    cancelActiveRequest("assistant-paused");
    stopSpeech();
    lastSentRef.current = "";
    activeTurnRef.current = null;
    setIsEnabled(false);
    transitionTo(VOICE_ASSISTANT_STATES.IDLE, "Assistant paused.");
  }, [
    cancelActiveRequest,
    clearPendingDispatch,
    stopSpeech,
    transitionTo,
  ]);

  const toggleAssistant = useCallback(() => {
    if (enabledRef.current) {
      stopAssistant();
      return;
    }

    startAssistant();
  }, [startAssistant, stopAssistant]);

  const clearConversation = useCallback(() => {
    clearPendingDispatch();
    cancelActiveRequest("conversation-reset");
    stopSpeech();
    activeTurnRef.current = null;
    lastSentRef.current = "";
    conversationIdRef.current = createConversationId();
    setMessages([]);
    transitionTo(
      isEnabled ? VOICE_ASSISTANT_STATES.LISTENING : VOICE_ASSISTANT_STATES.IDLE,
      isEnabled
        ? "Listening. Speak naturally and interrupt at any time."
        : "Assistant paused."
    );
  }, [
    cancelActiveRequest,
    clearPendingDispatch,
    isEnabled,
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
      clearToastTimers();
      cancelActiveRequest("assistant-unmounted");
      stopSpeech();
    };
  }, [cancelActiveRequest, clearPendingDispatch, clearToastTimers, stopSpeech]);

  const isListening = assistantState === VOICE_ASSISTANT_STATES.LISTENING;
  const isProcessing = assistantState === VOICE_ASSISTANT_STATES.THINKING;
  const isSpeaking = assistantState === VOICE_ASSISTANT_STATES.SPEAKING;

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
    recognitionSupported,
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
