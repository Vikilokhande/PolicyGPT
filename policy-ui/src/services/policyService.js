import API, {
  API_BASE_URL,
  getApiErrorMessage,
  getAuthHeaders,
} from "./api";

const ASK_TIMEOUT_MS = 180000;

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

export async function askPolicyQuestion(question, token, onChunk, onMetadata) {
  const payload =
    typeof question === "string"
      ? { question }
      : {
          question: question?.question || "",
          scope: question?.scope || "all",
          document_id: question?.documentId || question?.document_id || "",
          conversation_id: question?.conversationId || question?.conversation_id || "",
          conversation_title: question?.conversationTitle || question?.conversation_title || "",
          user_id: question?.userId || question?.user_id || "",
        };

  const controller = new AbortController();
  const timeoutId = window.setTimeout(() => controller.abort(), ASK_TIMEOUT_MS);
  let response;

  try {
    response = await fetch(`${API_BASE_URL}/ask`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...getAuthHeaders(token),
      },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });
  } catch (error) {
    if (error?.name === "AbortError") {
      throw new Error("The assistant request timed out while waiting for the backend.");
    }

    if (error instanceof TypeError || /failed to fetch/i.test(error?.message || "")) {
      throw new Error(
        `Unable to reach the backend at ${API_BASE_URL}. Verify the FastAPI server is running and accessible.`
      );
    }

    throw new Error(error?.message || "Unable to connect to the policy assistant.");
  } finally {
    window.clearTimeout(timeoutId);
  }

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
    if (error?.name === "AbortError") {
      throw new Error("The assistant response timed out while streaming from the backend.");
    }

    throw new Error(
      error?.message
        ? `The backend connection was interrupted: ${error.message}`
        : "The backend connection was interrupted while streaming the answer."
    );
  }

  return fullText;
}

export async function getPolicySources(question, token) {
  const payload =
    typeof question === "string"
      ? { question }
      : {
          question: question?.question || "",
          scope: question?.scope || "all",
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
