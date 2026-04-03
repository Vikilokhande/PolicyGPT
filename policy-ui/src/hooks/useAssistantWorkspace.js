import { useEffect, useMemo, useState } from "react";
import {
  addUploadedDocument,
  appendMessages,
  createChatMessage,
  createInitialChatState,
  createNewSessionState,
  deleteSession,
  ensureActiveSession,
  getDocumentInventory,
  hydrateServerHistory,
  loadChatState,
  renameSession,
  saveChatState,
  updateMessage,
} from "../services/chatService";
import {
  askPolicyQuestion,
  getChatHistory,
  getPolicyErrorMessage,
  getPolicySources,
} from "../services/policyService";
import { getDocuments } from "../services/documentService";

function getActiveSession(state) {
  const safeState = ensureActiveSession(state);
  return safeState.sessions.find((session) => session.id === safeState.activeSessionId) || safeState.sessions[0];
}

function deriveDefaultScope(role) {
  return role === "employee" ? "all" : "company";
}

function deriveSessionDocumentId(session) {
  const message = [...(session?.messages || [])]
    .reverse()
    .find((candidate) => candidate.documentId);

  return message?.documentId || "";
}

export default function useAssistantWorkspace({
  user,
  token,
  role = "employee",
  documentFilter,
}) {
  const [chatState, setChatState] = useState(createInitialChatState);
  const [searchValue, setSearchValue] = useState("");
  const [historySearch, setHistorySearch] = useState("");
  const [searchScope, setSearchScope] = useState(() => deriveDefaultScope(role));
  const [activeDocumentId, setActiveDocumentId] = useState("");
  const [busy, setBusy] = useState(false);
  const [hydrated, setHydrated] = useState(false);
  const [serverDocuments, setServerDocuments] = useState([]);
  const [toasts, setToasts] = useState([]);

  useEffect(() => {
    if (!user) {
      return;
    }

    const loadedState = loadChatState(user);
    const documents = getDocumentInventory(loadedState);

    setChatState(loadedState);
    setActiveDocumentId(
      deriveSessionDocumentId(getActiveSession(loadedState)) ||
        documents[0]?.documentId ||
        ""
    );
    setSearchScope(deriveDefaultScope(role));
    setHydrated(true);
  }, [role, user]);

  useEffect(() => {
    if (!user || !hydrated) {
      return;
    }

    saveChatState(user, chatState);
  }, [chatState, hydrated, user]);

  useEffect(() => {
    if (!token) {
      return;
    }

    let disposed = false;

    getChatHistory()
      .then((items) => {
        if (!disposed) {
          setChatState((current) => hydrateServerHistory(current, items));
        }
      })
      .catch((error) => {
        if (!disposed) {
          pushToast(getPolicyErrorMessage(error, "Unable to load recent chat history."), "error");
        }
      });

    return () => {
      disposed = true;
    };
  }, [token]);

  useEffect(() => {
    if (!token) {
      return;
    }

    let disposed = false;
    let refreshTimer;

    const refreshDocuments = () => {
      getDocuments()
        .then((items) => {
          if (!disposed) {
            setServerDocuments(items);
          }
        })
        .catch(() => {
          if (!disposed) {
            setServerDocuments([]);
          }
        });
    };

    refreshDocuments();
    refreshTimer = window.setInterval(refreshDocuments, 5000);

    return () => {
      disposed = true;
      window.clearInterval(refreshTimer);
    };
  }, [token]);

  function pushToast(message, tone = "success") {
    const id = `${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
    setToasts((current) => [...current, { id, message, tone }]);
    window.setTimeout(
      () => setToasts((current) => current.filter((toast) => toast.id !== id)),
      3600
    );
  }

  const documents = useMemo(() => {
    const localDocuments = getDocumentInventory(ensureActiveSession(chatState));
    const merged = new Map();

    [...localDocuments, ...serverDocuments]
      .filter((document) => (documentFilter ? documentFilter(document) : true))
      .forEach((document) => {
        if (!document?.id) {
          return;
        }

        merged.set(document.id, {
          ...merged.get(document.id),
          ...document,
        });
      });

    return Array.from(merged.values());
  }, [chatState, documentFilter, serverDocuments]);

  const sessions = useMemo(
    () => ensureActiveSession(chatState).sessions,
    [chatState]
  );
  const activeSession = useMemo(() => getActiveSession(chatState), [chatState]);
  const activeDocument = useMemo(
    () => documents.find((document) => document.documentId === activeDocumentId) || null,
    [activeDocumentId, documents]
  );
  const filteredDocuments = useMemo(() => {
    if (!searchValue.trim()) {
      return documents;
    }

    const query = searchValue.toLowerCase();
    return documents.filter((document) => {
      const content = `${document.name || ""} ${document.scopeLabel || ""} ${document.status || ""}`.toLowerCase();
      return content.includes(query);
    });
  }, [documents, searchValue]);
  const filteredMessages = useMemo(() => {
    const messages = activeSession?.messages || [];

    if (!searchValue.trim()) {
      return messages;
    }

    const query = searchValue.toLowerCase();
    return messages.filter((message) => {
      const content =
        `${message.content || ""} ${(message.sources || []).join(" ")} ${message.documentName || ""} ${message.documentId || ""}`
          .toLowerCase();
      return content.includes(query);
    });
  }, [activeSession, searchValue]);

  useEffect(() => {
    if (!activeSession) {
      return;
    }

    const preferredDocumentId = deriveSessionDocumentId(activeSession);

    if (preferredDocumentId) {
      setActiveDocumentId(preferredDocumentId);
      return;
    }

    if (activeDocumentId && documents.some((document) => document.documentId === activeDocumentId)) {
      return;
    }

    setActiveDocumentId("");
  }, [activeDocumentId, activeSession, documents]);

  async function sendMessage(question) {
    const value = question.trim();

    if (!value || busy || !token) {
      return;
    }

    const sessionId = activeSession.id;
    const payload = {
      question: value,
      scope: searchScope,
      documentId: activeDocument?.documentId || "",
    };
    const userMessage = createChatMessage({
      role: "user",
      content: value,
      scope: searchScope,
      documentId: payload.documentId,
    });
    const assistantMessage = createChatMessage({
      role: "assistant",
      content: "",
      status: "streaming",
      scope: searchScope,
      documentId: payload.documentId,
    });

    setBusy(true);
    setChatState((current) =>
      appendMessages(ensureActiveSession(current), sessionId, [userMessage, assistantMessage])
    );

    try {
      await askPolicyQuestion(
        payload,
        token,
        (partialAnswer) => {
          setChatState((current) =>
            updateMessage(current, sessionId, assistantMessage.id, () => ({
              content: partialAnswer,
              status: "streaming",
            }))
          );
        },
        (metadata) => {
          setChatState((current) =>
            updateMessage(current, sessionId, assistantMessage.id, () => metadata)
          );
        }
      );

      try {
        const metadata = await getPolicySources(payload);
        setChatState((current) =>
          updateMessage(current, sessionId, assistantMessage.id, () => ({
            ...metadata,
            status: "complete",
          }))
        );
      } catch (error) {
        setChatState((current) =>
          updateMessage(current, sessionId, assistantMessage.id, () => ({
            status: "complete",
          }))
        );
        pushToast(
          getPolicyErrorMessage(error, "The answer loaded, but source references could not be refreshed."),
          "error"
        );
      }
    } catch (error) {
      const message = getPolicyErrorMessage(error, "Unable to reach DockTalk right now.");
      setChatState((current) =>
        updateMessage(current, sessionId, assistantMessage.id, () => ({
          content: message,
          status: "error",
        }))
      );
      pushToast(message, "error");
    } finally {
      setBusy(false);
    }
  }

  function startNewChat() {
    setChatState((current) => createNewSessionState(ensureActiveSession(current)));
    setActiveDocumentId("");
    setSearchScope(deriveDefaultScope(role));
  }

  function selectSession(sessionId) {
    const nextSession = sessions.find((session) => session.id === sessionId);

    if (!nextSession) {
      return;
    }

    setChatState((current) => ({
      ...ensureActiveSession(current),
      activeSessionId: sessionId,
    }));
    setActiveDocumentId(deriveSessionDocumentId(nextSession));
  }

  function renameCurrentSession(sessionId, title) {
    setChatState((current) => renameSession(ensureActiveSession(current), sessionId, title));
  }

  function deleteCurrentSession(sessionId) {
    setChatState((current) => deleteSession(ensureActiveSession(current), sessionId));
  }

  function handleUploadComplete(document, options = {}) {
    setChatState((current) => addUploadedDocument(current, document));
    setActiveDocumentId(document.documentId || "");
    setSearchScope(options.scope || (role === "employee" ? "my-document" : "company"));
    pushToast(
      options.message || `${document.name} uploaded successfully and is processing in the background.`
    );
  }

  return {
    activeDocument,
    activeDocumentId,
    activeSession,
    busy,
    documents,
    filteredDocuments,
    filteredMessages,
    historySearch,
    searchScope,
    searchValue,
    sessions,
    toasts,
    deleteSession: deleteCurrentSession,
    handleUploadComplete,
    pushToast,
    renameSession: renameCurrentSession,
    selectDocument: setActiveDocumentId,
    selectSession,
    sendMessage,
    setHistorySearch,
    setSearchScope,
    setSearchValue,
    startNewChat,
  };
}
