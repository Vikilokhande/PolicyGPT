import {
  askPolicyQuestion,
  getPolicyErrorMessage,
} from "./policyService";
import { API_BASE_URL, getAuthHeaders } from "./api";

const VOICE_REQUEST_TIMEOUT_MS = 45000;
const VOICE_QUERY_TIMEOUT_MS = 180000;
const MIN_AUDIO_BYTES = 1000;

function createVoiceRequestController(timeoutMs, externalSignal) {
  const controller = new AbortController();
  const cleanupTasks = [];
  const timeoutId = window.setTimeout(() => {
    if (!controller.signal.aborted) {
      controller.abort(new DOMException("Request timed out.", "TimeoutError"));
    }
  }, timeoutMs);

  cleanupTasks.push(() => window.clearTimeout(timeoutId));

  if (externalSignal) {
    if (externalSignal.aborted) {
      controller.abort(externalSignal.reason);
    } else {
      const handleAbort = () => {
        if (!controller.signal.aborted) {
          controller.abort(externalSignal.reason);
        }
      };

      externalSignal.addEventListener("abort", handleAbort, { once: true });
      cleanupTasks.push(() => {
        externalSignal.removeEventListener("abort", handleAbort);
      });
    }
  }

  return {
    signal: controller.signal,
    cleanup() {
      cleanupTasks.forEach((task) => task());
    },
  };
}

export async function streamVoiceAssistantReply(
  {
    text,
    role,
    conversationId,
    conversationTitle = "Voice Assistant",
  },
  token,
  {
    signal,
    onChunk,
    onMetadata,
    onEvent,
  } = {}
) {
  return askPolicyQuestion(
    {
      question: text,
      scope: role,
      mode: role,
      role,
      conversationId,
      conversationTitle,
    },
    token,
    onChunk,
    onMetadata,
    onEvent,
    {
      keepalive: true,
      priority: "high",
      signal,
      timeoutMs: VOICE_REQUEST_TIMEOUT_MS,
    }
  );
}

export async function sendVoiceAssistantAudio(
  {
    audioBlob,
    role,
    conversationId,
    conversationTitle = "Voice Assistant",
  },
  token,
  { signal } = {}
) {
  if (!audioBlob || audioBlob.size < MIN_AUDIO_BYTES) {
    throw new Error("Audio too small or empty");
  }

  const requestController = createVoiceRequestController(VOICE_QUERY_TIMEOUT_MS, signal);
  const formData = new FormData();

  formData.append("file", audioBlob, "voice.webm");
  formData.append("scope", role || "company");
  formData.append("mode", role || "company");
  formData.append("conversation_id", conversationId || "");
  formData.append("conversation_title", conversationTitle);

  try {
    const response = await fetch(`${API_BASE_URL}/voice-query`, {
      method: "POST",
      headers: {
        ...getAuthHeaders(token),
      },
      body: formData,
      signal: requestController.signal,
    });

    let payload = {};
    try {
      payload = await response.json();
    } catch {
      payload = {};
    }

    if (payload?.error) {
      throw new Error(payload.error);
    }

    if (!response.ok) {
      throw new Error(
        payload?.detail ||
          payload?.error ||
          "Unable to process the voice request."
      );
    }

    return {
      transcript: payload?.transcript || "",
      answer: payload?.answer || "",
      source: payload?.source || null,
    };
  } catch (error) {
    if (
      error?.name === "TimeoutError" ||
      requestController.signal.reason?.name === "TimeoutError"
    ) {
      const timeoutError = new Error("Voice request timed out. Please try again.");
      timeoutError.name = "TimeoutError";
      throw timeoutError;
    }

    if (error?.name === "AbortError" || requestController.signal.aborted) {
      const abortError = new Error("The voice request was interrupted.");
      abortError.name = "AbortError";
      throw abortError;
    }

    if (error instanceof TypeError || /failed to fetch/i.test(error?.message || "")) {
      throw new Error(
        `Unable to reach the backend at ${API_BASE_URL}. Verify the FastAPI server is running and accessible.`
      );
    }

    throw error;
  } finally {
    requestController.cleanup();
  }
}

export function isVoiceAssistantAbortError(error) {
  return error?.name === "AbortError";
}

export function getVoiceAssistantErrorMessage(error, fallback) {
  return getPolicyErrorMessage(error, fallback);
}
