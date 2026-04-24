import API, {
  API_BASE_URL,
  getApiErrorMessage,
  getAuthHeaders,
} from "./api";

const ASK_TIMEOUT_MS = 180000;

function createRequestController(timeoutMs, externalSignal) {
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

function createAbortError(message, reason) {
  const error = new Error(message);
  error.name = "AbortError";
  error.reason = reason;
  return error;
}

function parseSseEvent(block) {
  const lines = block.split("\n");
  let event = "message";
  const dataLines = [];

  lines.forEach((line) => {
    if (line.startsWith("event:")) {
      event = line.slice(6).trim();
      return;
    }

    if (line.startsWith("data:")) {
      dataLines.push(line.slice(5).trimStart());
    }
  });

  let data = {};
  const rawData = dataLines.join("\n");
  if (rawData) {
    try {
      data = JSON.parse(rawData);
    } catch {
      data = { type: event, raw: rawData };
    }
  }

  return { event, data };
}

function refreshSourcesInBackground(payload, token, onMetadata) {
  window.setTimeout(() => {
    void getPolicySources(payload, token)
      .then((metadata) => {
        onMetadata?.(metadata);
      })
      .catch(() => {
        // Keep the streamed answer visible even if source hydration fails later.
      });
  }, 0);
}

function parseQueryMetadata(response) {
  const rawBoxes = response.headers.get("X-Highlight-Boxes");
  const rawSources = response.headers.get("X-Sources");

  let highlightBoxes = [];
  if (rawBoxes) {
    try {
      highlightBoxes = JSON.parse(rawBoxes);
    } catch {
      highlightBoxes = [];
    }
  }

  let sources = [];
  if (rawSources) {
    try {
      sources = JSON.parse(rawSources);
    } catch {
      sources = [];
    }
  }

  return {
    sources,
    documentName: response.headers.get("X-Document-Name") || "",
    documentId: response.headers.get("X-Document-Id") || "",
    pageNumber: Number(response.headers.get("X-Page-Number")) || null,
    highlightedPdfPath: response.headers.get("X-Highlighted-Pdf-Path") || "",
    sourceLink: response.headers.get("X-Source-Link") || "",
    highlightBoxes,
  };
}

export async function askPolicyQuestion(
  question,
  token,
  onChunk,
  onMetadata,
  onEvent,
  requestOptions = {}
) {
  const payload =
    typeof question === "string"
      ? { question }
      : {
          question: question?.question || "",
          scope: question?.scope || "all",
          mode: question?.mode || "",
          role: question?.role || "",
          document_id: question?.documentId || question?.document_id || "",
          conversation_id: question?.conversationId || question?.conversation_id || "",
          conversation_title: question?.conversationTitle || question?.conversation_title || "",
          user_id: question?.userId || question?.user_id || "",
        };

  const timeoutMs = Number(requestOptions?.timeoutMs || ASK_TIMEOUT_MS);
  const requestController = createRequestController(timeoutMs, requestOptions?.signal);
  let response;

  try {
    response = await fetch(`${API_BASE_URL}/ask`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "text/event-stream",
        ...getAuthHeaders(token),
      },
      body: JSON.stringify(payload),
      keepalive: requestOptions?.keepalive ?? false,
      priority: requestOptions?.priority || "auto",
      signal: requestController.signal,
    });
  } catch (error) {
    requestController.cleanup();

    if (error?.name === "AbortError" || requestController.signal.aborted) {
      if (requestOptions?.signal?.aborted) {
        throw createAbortError(
          "The assistant request was interrupted.",
          requestOptions.signal.reason
        );
      }

      throw createAbortError(
        "The assistant request timed out while waiting for the backend.",
        requestController.signal.reason
      );
    }

    if (error instanceof TypeError || /failed to fetch/i.test(error?.message || "")) {
      throw new Error(
        `Unable to reach the backend at ${API_BASE_URL}. Verify the FastAPI server is running and accessible.`
      );
    }

    throw new Error(error?.message || "Unable to connect to the policy assistant.");
  }

  try {
  let detail = "Unable to connect to the policy assistant.";

  if (!response.ok) {
    try {
      const data = await response.json();
      detail = data.detail || detail;
    } catch {
      const text = await response.text();
      detail = text || detail;
    }

    throw new Error(detail);
  }

  if (!response.body) {
    throw new Error("Streaming is not available for this response.");
  }

  onMetadata?.(parseQueryMetadata(response));

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let fullText = "";
  const contentType = response.headers.get("content-type") || "";

  if (contentType.includes("text/event-stream")) {
    let buffer = "";
    let streamFinished = false;
    let terminalError = null;

    try {
      while (!streamFinished) {
        const { value, done } = await reader.read();

        if (done) {
          break;
        }

        buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");

        while (buffer.includes("\n\n")) {
          const boundaryIndex = buffer.indexOf("\n\n");
          const rawBlock = buffer.slice(0, boundaryIndex).trim();
          buffer = buffer.slice(boundaryIndex + 2);

          if (!rawBlock) {
            continue;
          }

          const parsed = parseSseEvent(rawBlock);
          const payloadData = parsed.data || {};
          const eventType = payloadData.type || parsed.event;

          if (eventType === "status") {
            onEvent?.(payloadData);
            continue;
          }

          if (eventType === "token") {
            const nextChunk = payloadData.chunk ?? payloadData.token ?? "";
            fullText += nextChunk;
            onChunk(fullText);
            continue;
          }

          if (eventType === "complete" || payloadData.done) {
            onEvent?.(payloadData);
            streamFinished = true;
            await reader.cancel().catch(() => {});
            break;
          }

          if (eventType === "error") {
            if (payloadData.partial_answer) {
              fullText = payloadData.partial_answer;
              onChunk(fullText);
            }

            terminalError = new Error(
              payloadData.message || "The backend stream ended unexpectedly."
            );
            onEvent?.(payloadData);
            streamFinished = true;
            await reader.cancel().catch(() => {});
            break;
          }
        }
      }
    } catch (error) {
      if (error?.name === "AbortError" || requestOptions?.signal?.aborted) {
        if (requestOptions?.signal?.aborted) {
          throw createAbortError(
            "The assistant response was interrupted.",
            requestOptions.signal.reason
          );
        }

        throw createAbortError(
          "The assistant response timed out while streaming from the backend.",
          requestController.signal.reason
        );
      }

      throw new Error(
        error?.message
          ? `The backend connection was interrupted: ${error.message}`
          : "The backend connection was interrupted while streaming the answer."
      );
    }

    refreshSourcesInBackground(payload, token, onMetadata);

    if (terminalError && !fullText) {
      throw terminalError;
    }

    console.debug("frontend_final_render", { answer: fullText });
    return fullText;
  }

  try {
    while (true) {
      const { value, done } = await reader.read();

      if (done) {
        break;
      }

      fullText += decoder.decode(value, { stream: true });
      onChunk(fullText);
    }
  } catch (error) {
    if (error?.name === "AbortError" || requestOptions?.signal?.aborted) {
      if (requestOptions?.signal?.aborted) {
        throw createAbortError(
          "The assistant response was interrupted.",
          requestOptions.signal.reason
        );
      }

      throw createAbortError(
        "The assistant response timed out while streaming from the backend.",
        requestController.signal.reason
      );
    }

    throw new Error(
      error?.message
        ? `The backend connection was interrupted: ${error.message}`
        : "The backend connection was interrupted while streaming the answer."
    );
  }

  refreshSourcesInBackground(payload, token, onMetadata);

  console.debug("frontend_final_render", { answer: fullText });
  return fullText;
  } finally {
    requestController.cleanup();
  }
}

export async function getPolicySources(question, token) {
  const payload =
    typeof question === "string"
      ? { question }
      : {
          question: question?.question || "",
          scope: question?.scope || "all",
          mode: question?.mode || "",
          document_id: question?.documentId || question?.document_id || "",
        };

  const response = await API.post("/sources", payload, {
    headers: getAuthHeaders(token),
  });
  return {
    sources: response.data?.sources || [],
    documentName: response.data?.document_name || "",
    documentId: response.data?.document_id || "",
    pageNumber: response.data?.page_number || null,
    highlightedPdfPath: response.data?.highlighted_pdf_path || "",
    sourceLink: response.data?.source_link || "",
    highlightBoxes: response.data?.highlight_boxes || [],
  };
}

export async function uploadPolicyFile(file) {
  const formData = new FormData();
  formData.append("file", file);

  const response = await API.post("/upload", formData, {
    headers: {
      "Content-Type": "multipart/form-data",
    },
    onUploadProgress: undefined,
  });

  return response.data;
}

export async function uploadPolicyFileWithProgress(file, onProgress) {
  const formData = new FormData();
  formData.append("file", file);

  const response = await API.post("/upload", formData, {
    headers: {
      "Content-Type": "multipart/form-data",
    },
    onUploadProgress: (event) => {
      if (!event.total) {
        return;
      }

      onProgress?.(Math.round((event.loaded / event.total) * 100));
    },
  });

  return response.data;
}

export async function getChatHistory(token) {
  const response = await API.get("/chat-history", {
    headers: getAuthHeaders(token),
  });
  return response.data?.history || [];
}

export async function renameChatConversation(conversationId, title, token) {
  const response = await API.post("/chat-history/rename", {
    conversation_id: conversationId,
    title,
  }, {
    headers: getAuthHeaders(token),
  });

  return response.data;
}

export async function deleteChatConversation(conversationId, token) {
  const response = await API.post("/chat-history/delete", {
    conversation_id: conversationId,
  }, {
    headers: getAuthHeaders(token),
  });

  return response.data;
}

export async function summarizeDocument(file) {
  const formData = new FormData();
  formData.append("file", file);

  const response = await API.post("/summarize", formData, {
    headers: {
      "Content-Type": "multipart/form-data",
    },
  });

  return response.data;
}

export function getPolicyErrorMessage(error, fallback) {
  return getApiErrorMessage(error, fallback);
}
