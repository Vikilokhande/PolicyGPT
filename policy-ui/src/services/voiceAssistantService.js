import {
  askPolicyQuestion,
  getPolicyErrorMessage,
} from "./policyService";

const VOICE_REQUEST_TIMEOUT_MS = 45000;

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

export function isVoiceAssistantAbortError(error) {
  return error?.name === "AbortError";
}

export function getVoiceAssistantErrorMessage(error, fallback) {
  return getPolicyErrorMessage(error, fallback);
}
