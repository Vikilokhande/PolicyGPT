import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  addUploadedDocument,
  appendMessages,
  createBackendConversationId,
  createChatMessage,
  createInitialChatState,
  createNewSessionState,
  deleteSession,
  ensureActiveSession,
  getDocumentInventory,
  getSessionTitleFromText,
  hydrateServerHistory,
  loadChatState,
  migrateChatStateToScope,
  promoteSessionToConversation,
  renameSession,
  saveChatState,
  updateMessage,
} from "../services/chatService";
import {
  askPolicyQuestion,
  deleteChatConversation,
  getChatHistory,
  getPolicyErrorMessage,
  renameChatConversation,
} from "../services/policyService";
import {
  deleteDocumentRecord,
  getDocuments,
  reindexDocumentRecord,
  updateDocumentRecordFile,
} from "../services/documentService";

const HISTORY_POLL_INTERVAL_MS = 20000;
const DOCUMENT_POLL_INTERVAL_MS = 30000;
const PROGRESS_PHASES = [
  { delay: 0, phase: "thinking", label: "DockTalk is thinking" },
  { delay: 800, phase: "searching", label: "Searching documents" },
  { delay: 2000, phase: "analyzing", label: "Analyzing policies" },
  { delay: 4000, phase: "generating", label: "Generating answer" },
];
const STREAM_STATUS_LABELS = {
  searching: "Searching documents...",
  understanding: "Understanding question...",
  generating: "Generating answer...",
  verifying: "Verifying sources...",
};

function sourcesToSearchText(sources) {
  return (sources || [])
    .map((source) => {
      if (typeof source === "string") {
        return source;
      }

      if (source && typeof source === "object") {
        return (
          source.document_name ||
          source.documentName ||
          source.title ||
          source.name ||
          source.source ||
          ""
        );
      }

      return "";
    })
    .filter(Boolean)
    .join(" ");
}

const INITIAL_ACTIVE_QUERY_STATE = {
  activeConversationId: null,
  pendingMessageId: "",
  isGenerating: false,
  phase: "idle",
  startedAt: null,
  error: null,
};

const INITIAL_WORKSPACE_UI_STATE = {
  status: "READY",
  phaseLabel: "Assistant ready",
  lastCompletedAt: null,
};

const INITIAL_HISTORY_SYNC_STATE = {
  isRefreshingHistory: false,
  isRefreshingDocuments: false,
  lastHistorySyncAt: null,
  lastDocumentSyncAt: null,
};

function buildInitialMessagesState() {
  const initialState = createInitialChatState();
  return {
    sessions: initialState.sessions,
    activeSessionId: initialState.activeSessionId,
  };
}

function buildInitialDocumentState() {
  return {
    uploadedDocuments: [],
    dismissedDocumentIds: [],
  };
}

function ensureMessagesState(state) {
  if (!state?.sessions?.length) {
    return buildInitialMessagesState();
  }

  return {
    sessions: state.sessions,
    activeSessionId: state.sessions.some((session) => session.id === state.activeSessionId)
      ? state.activeSessionId
      : state.sessions[0].id,
  };
}

function toServiceState(messagesState) {
  const safeState = ensureMessagesState(messagesState);

  return {
    ...safeState,
    uploadedDocuments: [],
    dismissedDocumentIds: [],
    historyHydrated: false,
  };
}

function fromServiceState(state) {
  const safeState = ensureActiveSession(state);

  return {
    sessions: safeState.sessions,
    activeSessionId: safeState.activeSessionId,
  };
}

function composePersistedState(messagesState, documentState, historyHydrated = false) {
  const safeMessagesState = ensureMessagesState(messagesState);

  return {
    sessions: safeMessagesState.sessions,
    activeSessionId: safeMessagesState.activeSessionId,
    uploadedDocuments: documentState?.uploadedDocuments || [],
    dismissedDocumentIds: documentState?.dismissedDocumentIds || [],
    historyHydrated,
  };
}

function getActiveSession(messagesState) {
  const safeState = ensureMessagesState(messagesState);
  return (
    safeState.sessions.find((session) => session.id === safeState.activeSessionId) ||
    safeState.sessions[0]
  );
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

function isLocalSession(session) {
  return (
    (session?.source || "local") === "local" ||
    String(session?.id || "").startsWith("local-")
  );
}

function getSessionConversationId(session) {
  if (!session) {
    return null;
  }

  if (isLocalSession(session)) {
    return session.conversationId || session.conversation_id || null;
  }

  return session.conversationId || session.conversation_id || session.id || null;
}

function mergeDocumentList(documents, nextDocument) {
  if (!nextDocument?.id) {
    return documents;
  }

  return [
    nextDocument,
    ...documents.filter((document) => document.id !== nextDocument.id),
  ];
}

function removeDocumentFromList(documents, document) {
  const backendDocumentId = document?.backendDocumentId;
  const documentId = document?.documentId;

  return documents.filter((item) => {
    if (backendDocumentId !== null && backendDocumentId !== undefined) {
      return item.backendDocumentId !== backendDocumentId && item.id !== backendDocumentId;
    }

    if (documentId) {
      return item.documentId !== documentId;
    }

    return item.id !== document?.id;
  });
}

function getNormalizedBackendDocumentId(document) {
  const normalizedId = Number(document?.backendDocumentId ?? document?.id);

  if (!Number.isFinite(normalizedId) || Number.isNaN(normalizedId) || normalizedId <= 0) {
    return null;
  }

  return normalizedId;
}

function pruneUploadedDocuments(uploadedDocuments, serverItems) {
  if (!Array.isArray(uploadedDocuments) || uploadedDocuments.length === 0) {
    return uploadedDocuments;
  }

  const serverDocumentIds = new Set(
    (serverItems || [])
      .map((document) => getNormalizedBackendDocumentId(document))
      .filter((documentId) => documentId !== null)
  );

  let removedAnyDocument = false;

  const nextUploadedDocuments = uploadedDocuments.filter((document) => {
    const backendDocumentId = getNormalizedBackendDocumentId(document);

    if (backendDocumentId === null || !document?.isActionable) {
      return true;
    }

    const keepDocument = serverDocumentIds.has(backendDocumentId);

    if (!keepDocument) {
      removedAnyDocument = true;
    }

    return keepDocument;
  });

  return removedAnyDocument ? nextUploadedDocuments : uploadedDocuments;
}

function documentsAreEqual(currentDocuments, nextDocuments) {
  if (currentDocuments === nextDocuments) {
    return true;
  }

  if (!Array.isArray(currentDocuments) || !Array.isArray(nextDocuments)) {
    return false;
  }

  if (currentDocuments.length !== nextDocuments.length) {
    return false;
  }

  return currentDocuments.every((document, index) => {
    const nextDocument = nextDocuments[index];

    return (
      document?.id === nextDocument?.id &&
      document?.status === nextDocument?.status &&
      document?.documentId === nextDocument?.documentId &&
      document?.name === nextDocument?.name &&
      document?.lastReferencedAt === nextDocument?.lastReferencedAt &&
      document?.chunkCount === nextDocument?.chunkCount
    );
  });
}

export default function useAssistantWorkspace({
  user,
  token,
  role = "employee",
  documentFilter,
  serverDocumentVisibility = "visible",
}) {
  const [chatMessagesState, setChatMessagesState] = useState(buildInitialMessagesState);
  const [localDocumentState, setLocalDocumentState] = useState(buildInitialDocumentState);
  const [activeQueryState, setActiveQueryState] = useState(INITIAL_ACTIVE_QUERY_STATE);
  const [workspaceUiState, setWorkspaceUiState] = useState(INITIAL_WORKSPACE_UI_STATE);
  const [historySyncState, setHistorySyncState] = useState(INITIAL_HISTORY_SYNC_STATE);
  const [searchValue, setSearchValue] = useState("");
  const [historySearch, setHistorySearch] = useState("");
  const [searchScope, setSearchScope] = useState(() => deriveDefaultScope(role));
  const [serviceMode, setServiceMode] = useState("company");  // personal | company | hybrid
  const [activeDocumentId, setActiveDocumentId] = useState("");
  const [hydrated, setHydrated] = useState(false);
  const [serverDocuments, setServerDocuments] = useState([]);
  const [documentActionState, setDocumentActionState] = useState({});
  const [toasts, setToasts] = useState([]);
  const activeQueryStateRef = useRef(INITIAL_ACTIVE_QUERY_STATE);
  const chatMessagesStateRef = useRef(buildInitialMessagesState());
  const localDocumentStateRef = useRef(buildInitialDocumentState());
  const progressTimersRef = useRef([]);
  const streamedMessageIdsRef = useRef(new Set());
  const streamedAnswerBuffersRef = useRef({});
  const historyRequestVersionRef = useRef(0);
  const isUserTypingRef = useRef(false);
  const sessionJustResetRef = useRef(false);

  const shouldSuppressRemoteSync = useCallback(() => {
    const currentActiveSession = getActiveSession(chatMessagesStateRef.current);
    const currentActiveConversationId = activeQueryStateRef.current.activeConversationId;
    const sessionMessages = currentActiveSession?.messages || [];

    return (
      !currentActiveConversationId ||
      (sessionJustResetRef.current && sessionMessages.length === 0) ||
      activeQueryStateRef.current.isGenerating ||
      isUserTypingRef.current ||
      isLocalSession(currentActiveSession) ||
      currentActiveConversationId.startsWith("local-")
    );
  }, []);

  const clearProgressTimers = useCallback(() => {
    progressTimersRef.current.forEach((timer) => window.clearTimeout(timer));
    progressTimersRef.current = [];
  }, []);

  const pushToast = useCallback((message, tone = "success") => {
    const id = `${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
    setToasts((current) => [...current, { id, message, tone }]);
    window.setTimeout(
      () => setToasts((current) => current.filter((toast) => toast.id !== id)),
      3600
    );
  }, []);

  useEffect(() => {
    activeQueryStateRef.current = activeQueryState;
  }, [activeQueryState]);

  useEffect(() => {
    chatMessagesStateRef.current = chatMessagesState;
  }, [chatMessagesState]);

  useEffect(() => {
    localDocumentStateRef.current = localDocumentState;
  }, [localDocumentState]);

  const notifyInputFocus = useCallback(() => {
    isUserTypingRef.current = true;
  }, []);

  const notifyInputBlur = useCallback(() => {
    isUserTypingRef.current = false;
  }, []);

  useEffect(() => {
    if (!user) {
      return;
    }

    // Migrate old unscoped data to 'company' scope on first load
    migrateChatStateToScope(user);

    const loadedState = ensureActiveSession(loadChatState(user, serviceMode));
    const loadedMessagesState = {
      sessions: loadedState.sessions,
      activeSessionId: loadedState.activeSessionId,
    };
    const loadedDocumentState = {
      uploadedDocuments: loadedState.uploadedDocuments || [],
      dismissedDocumentIds: loadedState.dismissedDocumentIds || [],
    };
    const documents = getDocumentInventory(
      composePersistedState(loadedMessagesState, loadedDocumentState, loadedState.historyHydrated)
    );
    const loadedActiveSession = getActiveSession(loadedMessagesState);

    const nextActiveQueryState = {
      ...INITIAL_ACTIVE_QUERY_STATE,
      activeConversationId: getSessionConversationId(loadedActiveSession),
    };

    chatMessagesStateRef.current = loadedMessagesState;
    localDocumentStateRef.current = loadedDocumentState;
    activeQueryStateRef.current = nextActiveQueryState;
    setChatMessagesState(loadedMessagesState);
    setLocalDocumentState(loadedDocumentState);
    setActiveDocumentId(
      deriveSessionDocumentId(loadedActiveSession) ||
      documents[0]?.documentId ||
      ""
    );
    setSearchScope(deriveDefaultScope(role));
    sessionJustResetRef.current = !getSessionConversationId(loadedActiveSession);
    setActiveQueryState(nextActiveQueryState);
    setWorkspaceUiState(INITIAL_WORKSPACE_UI_STATE);
    setHistorySyncState(() => ({
      ...INITIAL_HISTORY_SYNC_STATE,
      lastHistorySyncAt: loadedState.historyHydrated ? new Date().toISOString() : null,
    }));
    setHydrated(true);
  }, [role, user, serviceMode]);

  useEffect(() => {
    if (!user || !hydrated) {
      return;
    }

    saveChatState(
      user,
      composePersistedState(
        chatMessagesState,
        localDocumentState,
        Boolean(historySyncState.lastHistorySyncAt)
      ),
      serviceMode
    );
  }, [chatMessagesState, historySyncState.lastHistorySyncAt, hydrated, localDocumentState, serviceMode, user]);

  const refreshHistory = useCallback(
    async ({ silent = false } = {}) => {
      if (!token) {
        return;
      }

      if (shouldSuppressRemoteSync()) {
        return;
      }

      const requestVersion = historyRequestVersionRef.current;

      setHistorySyncState((current) => ({
        ...current,
        isRefreshingHistory: true,
      }));

      try {
        const items = await getChatHistory(token);

        if (requestVersion !== historyRequestVersionRef.current || shouldSuppressRemoteSync()) {
          setHistorySyncState((current) => ({
            ...current,
            isRefreshingHistory: false,
          }));
          return;
        }

        setChatMessagesState((current) => {
          const currentActiveSession = getActiveSession(current);
          const protectedConversationIds = [
            currentActiveSession?.id,
            currentActiveSession?.conversationId,
          ].filter(Boolean);
          const mergedState = hydrateServerHistory(
            composePersistedState(current, localDocumentStateRef.current, true),
            items,
            protectedConversationIds.length
              ? {
                  protectedConversationIds,
                }
              : {}
          );

          return fromServiceState(mergedState);
        });

        setHistorySyncState((current) => ({
          ...current,
          isRefreshingHistory: false,
          lastHistorySyncAt: new Date().toISOString(),
        }));
      } catch (error) {
        setHistorySyncState((current) => ({
          ...current,
          isRefreshingHistory: false,
        }));

        if (!silent) {
          pushToast(
            getPolicyErrorMessage(error, "Unable to load recent chat history."),
            "error"
          );
        }
      }
    },
    [pushToast, shouldSuppressRemoteSync, token]
  );

  const refreshDocuments = useCallback(async () => {
    if (!token) {
      return;
    }

    setHistorySyncState((current) => ({
      ...current,
      isRefreshingDocuments: true,
    }));

    try {
      const items = await getDocuments(token);

      setLocalDocumentState((current) => {
        const nextUploadedDocuments = pruneUploadedDocuments(current.uploadedDocuments, items);

        if (nextUploadedDocuments === current.uploadedDocuments) {
          return current;
        }

        const removedDocumentIds = current.uploadedDocuments.length - nextUploadedDocuments.length;

        if (removedDocumentIds <= 0) {
          return current;
        }

        return {
          ...current,
          uploadedDocuments: nextUploadedDocuments,
        };
      });
      setServerDocuments((current) => (documentsAreEqual(current, items) ? current : items));
      setHistorySyncState((current) => ({
        ...current,
        isRefreshingDocuments: false,
        lastDocumentSyncAt: new Date().toISOString(),
      }));
    } catch {
      setServerDocuments([]);
      setHistorySyncState((current) => ({
        ...current,
        isRefreshingDocuments: false,
      }));
    }
  }, [token]);

  useEffect(() => {
    if (!token) {
      return undefined;
    }

    let disposed = false;

    const syncHistory = async (silent) => {
      if (disposed) {
        return;
      }

      await refreshHistory({ silent });
    };

    void syncHistory(false);

    const timer = window.setInterval(() => {
      void syncHistory(true);
    }, HISTORY_POLL_INTERVAL_MS);

    return () => {
      disposed = true;
      window.clearInterval(timer);
    };
  }, [refreshHistory, token]);

  useEffect(() => {
    if (!token) {
      return undefined;
    }

    let disposed = false;

    const syncDocuments = async () => {
      if (disposed) {
        return;
      }

      await refreshDocuments();
    };

    void syncDocuments();

    const timer = window.setInterval(() => {
      void syncDocuments();
    }, DOCUMENT_POLL_INTERVAL_MS);

    return () => {
      disposed = true;
      window.clearInterval(timer);
    };
  }, [refreshDocuments, token]);

  useEffect(() => () => {
    clearProgressTimers();
  }, [clearProgressTimers]);

  const persistedChatState = useMemo(
    () =>
      composePersistedState(
        chatMessagesState,
        localDocumentState,
        Boolean(historySyncState.lastHistorySyncAt)
      ),
    [chatMessagesState, historySyncState.lastHistorySyncAt, localDocumentState]
  );

  const sessions = useMemo(
    () => ensureMessagesState(chatMessagesState).sessions,
    [chatMessagesState]
  );
  const activeSession = useMemo(
    () => getActiveSession(chatMessagesState),
    [chatMessagesState]
  );
  const localDocuments = useMemo(
    () => getDocumentInventory(persistedChatState),
    [persistedChatState]
  );
  const visibleServerDocuments = useMemo(() => {
    if (serverDocumentVisibility === "history-only") {
      return [];
    }

    return serverDocuments;
  }, [serverDocumentVisibility, serverDocuments]);
  const documents = useMemo(() => {
    const merged = new Map();

    [...localDocuments, ...visibleServerDocuments]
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
  }, [documentFilter, localDocuments, visibleServerDocuments]);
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
      const content =
        `${document.name || ""} ${document.scopeLabel || ""} ${document.status || ""}`
          .toLowerCase();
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
        `${message.content || ""} ${sourcesToSearchText(message.sources)} ${message.documentName || ""} ${message.documentId || ""}`
          .toLowerCase();
      return content.includes(query);
    });
  }, [activeSession, searchValue]);
  const busy = activeQueryState.isGenerating;
  const statusLabel = useMemo(() => {
    if (workspaceUiState.status === "PROCESSING") {
      return workspaceUiState.phaseLabel || "Processing";
    }

    if (workspaceUiState.status === "COMPLETE") {
      return "Answer ready";
    }

    if (workspaceUiState.status === "ERROR") {
      return workspaceUiState.phaseLabel || "Request failed";
    }

    return "Assistant ready";
  }, [workspaceUiState]);

  useEffect(() => {
    if (!activeSession) {
      return;
    }

    const preferredDocumentId = deriveSessionDocumentId(activeSession);

    if (preferredDocumentId) {
      setActiveDocumentId(preferredDocumentId);
      return;
    }

    if (
      activeDocumentId &&
      documents.some((document) => document.documentId === activeDocumentId)
    ) {
      return;
    }

    setActiveDocumentId(documents[0]?.documentId || "");
  }, [activeDocumentId, activeSession, documents]);

  const scheduleProgressUpdates = useCallback(
    (sessionId, messageId) => {
      clearProgressTimers();

      PROGRESS_PHASES.forEach(({ delay, phase, label }) => {
        const timer = window.setTimeout(() => {
          setActiveQueryState((current) => {
            if (!current.isGenerating || current.pendingMessageId !== messageId) {
              return current;
            }

            return {
              ...current,
              phase,
            };
          });

          setWorkspaceUiState((current) => {
            if (current.status !== "PROCESSING") {
              return current;
            }

            return {
              ...current,
              status: "PROCESSING",
              phaseLabel: label,
            };
          });

          void label;
        }, delay);

        progressTimersRef.current.push(timer);
      });
    },
    [clearProgressTimers]
  );

  async function sendMessage(question) {
    const value = question.trim();

    if (!value || activeQueryStateRef.current.isGenerating || !token) {
      return;
    }

    const session = activeSession || getActiveSession(chatMessagesState);
    const sessionId = session.id;
    const requestConversationId = session.conversationId || createBackendConversationId();
    const payload = {
      question: value,
      scope: searchScope,
      mode: serviceMode,  // personal | company | hybrid
      documentId: activeDocument?.documentId || "",
      conversationId: requestConversationId,
      conversationTitle:
        session.title && session.title !== "New chat"
          ? session.title
          : getSessionTitleFromText(value),
      userId: user?.id || user?.employee_id || user?.username || "",
    };
    const userMessage = createChatMessage({
      role: "user",
      content: value,
      scope: searchScope,
      documentId: payload.documentId,
    });
    const assistantMessage = {
      ...createChatMessage({
        role: "assistant",
        content: "",
        status: "streaming",
        scope: searchScope,
        documentId: payload.documentId,
      }),
      placeholderActive: true,
    };

    streamedMessageIdsRef.current.delete(assistantMessage.id);
    streamedAnswerBuffersRef.current[assistantMessage.id] = "";
    sessionJustResetRef.current = false;

    setChatMessagesState((current) =>
      fromServiceState(
        appendMessages(toServiceState(current), sessionId, [userMessage, assistantMessage])
      )
    );
    setActiveQueryState({
      activeConversationId: requestConversationId,
      pendingMessageId: assistantMessage.id,
      isGenerating: true,
      phase: "thinking",
      startedAt: new Date().toISOString(),
      error: null,
    });
    setWorkspaceUiState((current) => ({
      ...current,
      status: "PROCESSING",
      phaseLabel: PROGRESS_PHASES[0].label,
    }));

    scheduleProgressUpdates(sessionId, assistantMessage.id);

    try {
      const fullAnswer = await askPolicyQuestion(
        payload,
        token,
        (partialAnswer) => {
          const isFirstChunk = !streamedMessageIdsRef.current.has(assistantMessage.id);
          streamedMessageIdsRef.current.add(assistantMessage.id);
          streamedAnswerBuffersRef.current[assistantMessage.id] = partialAnswer || "";

          // On first arriving token, immediately clear the progress phase
          // and show "Streaming" so users see instant response feedback
          if (isFirstChunk) {
            clearProgressTimers();
            setActiveQueryState((current) =>
              current.isGenerating
                ? { ...current, phase: "streaming" }
                : current
            );
            setWorkspaceUiState((current) => ({
              ...current,
              status: "PROCESSING",
              phaseLabel: "Streaming answer...",
            }));
          }

          setChatMessagesState((current) =>
            fromServiceState(
              updateMessage(toServiceState(current), sessionId, assistantMessage.id, () => ({
                content: partialAnswer,
                placeholderActive: false,
                status: "streaming",
              }))
            )
          );
        },
        (metadata) => {
          setChatMessagesState((current) =>
            fromServiceState((() => {
              const serviceState = toServiceState(current);
              const targetSessionId = serviceState.sessions.some(
                (sessionItem) => sessionItem.id === requestConversationId
              )
                ? requestConversationId
                : sessionId;

              return updateMessage(serviceState, targetSessionId, assistantMessage.id, (message) => ({
                ...message,
                ...metadata,
                status: message.status,
              }));
            })())
          );
        },
        (event) => {
          if (event?.type !== "status" || !STREAM_STATUS_LABELS[event.status]) {
            return;
          }

          const nextLabel = STREAM_STATUS_LABELS[event.status];

          setActiveQueryState((current) => (
            current.isGenerating
              ? {
                  ...current,
                  phase: event.status,
                }
              : current
          ));

          setWorkspaceUiState((current) => ({
            ...current,
            status: current.status === "ERROR" ? "ERROR" : "PROCESSING",
            phaseLabel: nextLabel,
          }));
        }
      );

      clearProgressTimers();

      const shouldPromoteSession = isLocalSession(session);
      const resolvedSessionId =
        shouldPromoteSession && sessionId !== requestConversationId
          ? requestConversationId
          : sessionId;

      if (shouldPromoteSession) {
        setChatMessagesState((current) =>
          fromServiceState(
            promoteSessionToConversation(
              toServiceState(current),
              sessionId,
              requestConversationId
            )
          )
        );
      }

      const finalRenderedAnswer =
        streamedAnswerBuffersRef.current[assistantMessage.id] || fullAnswer || "";
      console.debug("frontend_final_render", {
        messageId: assistantMessage.id,
        answer: finalRenderedAnswer,
      });

      if (!streamedMessageIdsRef.current.has(assistantMessage.id)) {
        setChatMessagesState((current) =>
          fromServiceState(
            updateMessage(toServiceState(current), resolvedSessionId, assistantMessage.id, () => ({
              content: finalRenderedAnswer,
              placeholderActive: false,
              status: "complete",
            }))
          )
        );
      } else {
        setChatMessagesState((current) =>
          fromServiceState(
            updateMessage(toServiceState(current), resolvedSessionId, assistantMessage.id, (message) => ({
              ...message,
              content: message.content,
              placeholderActive: false,
              status: "complete",
            }))
          )
        );
      }

      setActiveQueryState({
        activeConversationId: requestConversationId,
        pendingMessageId: "",
        isGenerating: false,
        phase: "complete",
        startedAt: null,
        error: null,
      });
      setWorkspaceUiState((current) => ({
        ...current,
        status: "COMPLETE",
        phaseLabel: "Answer ready",
        lastCompletedAt: new Date().toISOString(),
      }));
    } catch (error) {
      clearProgressTimers();

      const message = getPolicyErrorMessage(error, "Unable to reach DockTalk right now.");

      setChatMessagesState((current) =>
        fromServiceState(
          updateMessage(toServiceState(current), sessionId, assistantMessage.id, () => ({
            content: message,
            placeholderActive: false,
            status: "error",
          }))
        )
      );
      setActiveQueryState({
        activeConversationId: getSessionConversationId(session),
        pendingMessageId: "",
        isGenerating: false,
        phase: "error",
        startedAt: null,
        error: message,
      });
      setWorkspaceUiState((current) => ({
        ...current,
        status: "ERROR",
        phaseLabel: "Request failed",
      }));
      pushToast(message, "error");
    } finally {
      delete streamedAnswerBuffersRef.current[assistantMessage.id];
    }
  }

  const startNewChat = useCallback(() => {
    historyRequestVersionRef.current += 1;
    clearProgressTimers();
    streamedMessageIdsRef.current.clear();
    isUserTypingRef.current = false;
    sessionJustResetRef.current = true;
    const nextState = createNewSessionState(toServiceState(chatMessagesStateRef.current));
    const nextMessagesState = fromServiceState(nextState);
    const nextActiveQueryState = {
      ...INITIAL_ACTIVE_QUERY_STATE,
      activeConversationId: null,
    };

    chatMessagesStateRef.current = nextMessagesState;
    activeQueryStateRef.current = nextActiveQueryState;
    setChatMessagesState(nextMessagesState);
    setActiveDocumentId("");
    setSearchScope(deriveDefaultScope(role));
    setActiveQueryState(nextActiveQueryState);
    setWorkspaceUiState((current) => ({
      ...current,
      status: "READY",
      phaseLabel: "Assistant ready",
    }));
    setHistorySyncState((current) => ({
      ...current,
      isRefreshingHistory: false,
      isRefreshingDocuments: false,
    }));
  }, [clearProgressTimers, role]);

  function selectSession(sessionId) {
    const nextSession = sessions.find((session) => session.id === sessionId);

    if (!nextSession) {
      return;
    }

    sessionJustResetRef.current = !getSessionConversationId(nextSession);
    setChatMessagesState((current) => ({
      ...ensureMessagesState(current),
      activeSessionId: sessionId,
    }));
    setActiveQueryState((current) => ({
      ...current,
      activeConversationId: getSessionConversationId(nextSession),
    }));
    setActiveDocumentId(deriveSessionDocumentId(nextSession));
  }

  async function renameCurrentSession(sessionId, title) {
    const session = sessions.find((item) => item.id === sessionId);
    const nextTitle = title.trim();

    if (!nextTitle) {
      return false;
    }

    setChatMessagesState((current) =>
      fromServiceState(renameSession(toServiceState(current), sessionId, nextTitle))
    );

    if (!token || isLocalSession(session) || !session?.conversationId) {
      return true;
    }

    try {
      await renameChatConversation(session.conversationId, nextTitle, token);
      return true;
    } catch (error) {
      pushToast(
        getPolicyErrorMessage(error, "Unable to rename this chat right now."),
        "error"
      );
      return false;
    }
  }

  async function deleteCurrentSession(sessionId) {
    const session = sessions.find((item) => item.id === sessionId);
    const nextState = deleteSession(toServiceState(chatMessagesStateRef.current), sessionId);
    const nextActiveSession =
      nextState.sessions.find((item) => item.id === nextState.activeSessionId) || nextState.sessions[0];

    sessionJustResetRef.current = !getSessionConversationId(nextActiveSession);
    setChatMessagesState(fromServiceState(nextState));
    setActiveQueryState((current) => ({
      ...current,
      activeConversationId: getSessionConversationId(nextActiveSession),
    }));

    if (!token || isLocalSession(session) || !session?.conversationId) {
      return true;
    }

    try {
      await deleteChatConversation(session.conversationId, token);
      return true;
    } catch (error) {
      pushToast(
        getPolicyErrorMessage(error, "Unable to delete this chat right now."),
        "error"
      );
      return false;
    }
  }

  function handleUploadComplete(document, options = {}) {
    setLocalDocumentState((current) => {
      const nextState = addUploadedDocument(
        {
          uploadedDocuments: current.uploadedDocuments,
          dismissedDocumentIds: current.dismissedDocumentIds,
        },
        document
      );

      return {
        uploadedDocuments: nextState.uploadedDocuments,
        dismissedDocumentIds: nextState.dismissedDocumentIds,
      };
    });
    setActiveDocumentId(document.documentId || "");
    setSearchScope(options.scope || (role === "employee" ? "my-document" : "company"));
    pushToast(
      options.message ||
        `${document.name} uploaded successfully and is processing in the background.`
    );
  }

  async function runDocumentAction(action, document, options = {}) {
    if (!token || !document?.isActionable) {
      return false;
    }

    const actionId = getNormalizedBackendDocumentId(document);

    if (actionId === null) {
      pushToast("Invalid document ID.", "error");
      return false;
    }

    setDocumentActionState((current) => ({
      ...current,
      [actionId]: action,
    }));

    try {
      let result;

      if (action === "delete") {
        result = await deleteDocumentRecord(actionId, token);
        setServerDocuments((current) => removeDocumentFromList(current, document));
        setLocalDocumentState((current) => ({
          ...current,
          uploadedDocuments: removeDocumentFromList(current.uploadedDocuments, document),
        }));
      } else if (action === "reindex") {
        result = await reindexDocumentRecord(actionId, token);

        if (result?.document) {
          setServerDocuments((current) => mergeDocumentList(current, result.document));
        }
      } else if (action === "update") {
        result = await updateDocumentRecordFile(actionId, options.file, token);

        if (result?.document) {
          setServerDocuments((current) => mergeDocumentList(current, result.document));
          setLocalDocumentState((current) => ({
            ...current,
            uploadedDocuments: mergeDocumentList(current.uploadedDocuments, result.document),
          }));
        }
      } else {
        return false;
      }

      const fallbackMessage =
        action === "delete"
          ? `${document.name} deleted successfully.`
          : action === "reindex"
            ? `${document.name} reindex started successfully.`
            : `${document.name} replacement uploaded successfully.`;
      pushToast(result?.message || fallbackMessage);
      return result;
    } catch (error) {
      const message = getPolicyErrorMessage(error, "Unable to complete that document action.");
      pushToast(message, "error");
      throw new Error(message);
    } finally {
      setDocumentActionState((current) => {
        const nextState = { ...current };
        delete nextState[actionId];
        return nextState;
      });
    }
  }

  return {
    activeDocument,
    activeDocumentId,
    activeQueryState,
    activeSession,
    busy,
    chatMessagesState,
    documentActionState,
    documents,
    filteredDocuments,
    filteredMessages,
    historySearch,
    historySyncState,
    searchScope,
    searchValue,
    serviceMode,
    sessions,
    statusLabel,
    toasts,
    workspaceUiState,
    deleteSession: deleteCurrentSession,
    handleUploadComplete,
    pushToast,
    renameSession: renameCurrentSession,
    runDocumentAction,
    selectDocument: setActiveDocumentId,
    selectSession,
    sendMessage,
    setHistorySearch,
    setSearchScope,
    setSearchValue,
    setServiceMode,
    startNewChat,
    notifyInputBlur,
    notifyInputFocus,
  };
}
