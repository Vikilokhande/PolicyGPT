import { useCallback, useEffect, useMemo, useRef, useState } from "react";

function resolveSpeechRecognition() {
  if (typeof window === "undefined") {
    return null;
  }

  return window.SpeechRecognition || window.webkitSpeechRecognition || null;
}

function getTranscript(result) {
  return Array.from(result || [])
    .map((option) => option?.transcript || "")
    .join(" ")
    .replace(/\s+/g, " ")
    .trim();
}

export default function useRealtimeSpeechRecognition({
  enabled,
  lang = "en-IN",
  onSpeechStart,
  onSpeechEnd,
  onTranscriptCandidate,
  onError,
}) {
  const [interimTranscript, setInterimTranscript] = useState("");
  const [isListening, setIsListening] = useState(false);
  const recognitionRef = useRef(null);
  const restartTimerRef = useRef(0);
  const keepAliveRef = useRef(false);
  const callbacksRef = useRef({
    onSpeechStart,
    onSpeechEnd,
    onTranscriptCandidate,
    onError,
  });
  const recognitionSupported = useMemo(() => Boolean(resolveSpeechRecognition()), []);

  useEffect(() => {
    callbacksRef.current = {
      onSpeechStart,
      onSpeechEnd,
      onTranscriptCandidate,
      onError,
    };
  }, [onError, onSpeechEnd, onSpeechStart, onTranscriptCandidate]);

  const stopRecognition = useCallback((abort = false) => {
    window.clearTimeout(restartTimerRef.current);
    const recognition = recognitionRef.current;

    if (!recognition) {
      return;
    }

    try {
      if (abort) {
        recognition.abort();
      } else {
        recognition.stop();
      }
    } catch {
      // Ignore browser-managed duplicate stop requests.
    }
  }, []);

  const startRecognition = useCallback(() => {
    const SpeechRecognition = resolveSpeechRecognition();

    if (!SpeechRecognition) {
      callbacksRef.current.onError?.({
        error: "unsupported",
        message: "Speech recognition is not available in this browser.",
      });
      return false;
    }

    const recognition = recognitionRef.current || new SpeechRecognition();
    recognitionRef.current = recognition;

    recognition.lang = lang;
    recognition.continuous = true;
    recognition.interimResults = true;
    recognition.maxAlternatives = 1;

    recognition.onstart = () => {
      setIsListening(true);
    };

    recognition.onspeechstart = () => {
      callbacksRef.current.onSpeechStart?.();
    };

    recognition.onspeechend = () => {
      callbacksRef.current.onSpeechEnd?.();
    };

    recognition.onresult = (event) => {
      let latestInterim = "";

      for (let index = event.resultIndex; index < event.results.length; index += 1) {
        const result = event.results[index];
        const transcript = getTranscript(result);
        const confidence = Number(result?.[0]?.confidence || 0);

        if (!transcript) {
          continue;
        }

        if (result.isFinal) {
          setInterimTranscript("");
          callbacksRef.current.onTranscriptCandidate?.({
            transcript,
            confidence,
            isFinal: true,
          });
          continue;
        }

        latestInterim = transcript;
        callbacksRef.current.onTranscriptCandidate?.({
          transcript,
          confidence,
          isFinal: false,
        });
      }

      setInterimTranscript(latestInterim);
    };

    recognition.onerror = (event) => {
      setIsListening(false);
      callbacksRef.current.onError?.(event);
    };

    recognition.onend = () => {
      setIsListening(false);
      setInterimTranscript("");

      if (!keepAliveRef.current) {
        return;
      }

      restartTimerRef.current = window.setTimeout(() => {
        try {
          recognition.start();
        } catch {
          // The browser may still be tearing down the recognizer.
        }
      }, 220);
    };

    try {
      recognition.start();
      return true;
    } catch (error) {
      const normalizedMessage = String(error?.message || "").toLowerCase();

      if (normalizedMessage.includes("already started")) {
        return true;
      }

      callbacksRef.current.onError?.({
        error: "start-failed",
        message: "Unable to start voice recognition.",
      });
      return false;
    }
  }, [lang]);

  useEffect(() => {
    keepAliveRef.current = Boolean(enabled);

    if (!enabled) {
      setInterimTranscript("");
      setIsListening(false);
      stopRecognition(true);
      return undefined;
    }

    startRecognition();

    return () => {
      keepAliveRef.current = false;
      stopRecognition(true);
    };
  }, [enabled, startRecognition, stopRecognition]);

  useEffect(() => {
    return () => {
      keepAliveRef.current = false;
      stopRecognition(true);
    };
  }, [stopRecognition]);

  return {
    interimTranscript,
    isListening,
    recognitionSupported,
    startRecognition,
    stopRecognition,
  };
}
