export const CHAT_STORAGE_PREFIX = "policygpt-chat-state";

function getSourceDisplayText(source) {
  if (typeof source === "string") {
    return source.split(/[\\/]/).pop() || source;
  }

  if (source && typeof source === "object") {
    const documentName =
      source.document_name ||
      source.documentName ||
      source.title ||
      source.name ||
      source.source ||
      "";
    if (documentName) {
      return String(documentName).split(/[\\/]/).pop() || String(documentName);
    }
  }

  return "";
}

function uniqueId(prefix) {
  return `${prefix}_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
}

function createLocalSessionId() {
  return `local-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

export function createBackendConversationId() {
  return uniqueId("chat");
}

function withSortedSessions(sessions) {
  return sessions
    .slice()
    .sort(
      (left, right) =>
        new Date(right.updatedAt).getTime() - new Date(left.updatedAt).getTime()
    );
}

export function getChatStorageKey(user, scope) {
  const userKey = user?.employee_id || user?.username || "anonymous";
  const scopeKey = scope ? `:${scope}` : "";
  return `${CHAT_STORAGE_PREFIX}${scopeKey}:${userKey}`;
}

/**
 * Migrate unscoped chat state to 'company' scope (one-time).
 */
export function migrateChatStateToScope(user) {
  const oldKey = getChatStorageKey(user);
  const newKey = getChatStorageKey(user, "company");
  if (!localStorage.getItem(newKey) && localStorage.getItem(oldKey)) {
    localStorage.setItem(newKey, localStorage.getItem(oldKey));
  }
}

export function getSessionTitleFromText(value) {
  const text = (value || "").replace(/\s+/g, " ").trim();

  if (!text) {
    return "New chat";
  }

  return text.length > 48 ? `${text.slice(0, 48).trim()}...` : text;
}

export function createChatMessage({
  id,
  role,
  content = "",
  timestamp,
  sources = [],
  documentName = "",
  documentId = "",
  pageNumber = null,
  highlightedPdfPath = "",
  sourceLink = "",
  highlightBoxes = [],
  status = "complete",
  scope = "all",
}) {
  return {
    id: id || uniqueId("msg"),
    role,
    content,
    timestamp: timestamp || new Date().toISOString(),
    sources,
    documentName,
    documentId,
    pageNumber,
    highlightedPdfPath,
    sourceLink,
    highlightBoxes,
    status,
    scope,
  };
}

export function createChatSession(overrides = {}) {
  const now = new Date().toISOString();
  const conversationId = overrides.conversationId || overrides.conversation_id || overrides.id || uniqueId("chat");
  const createdAt = overrides.createdAt || overrides.created_at || now;
  const updatedAt = overrides.updatedAt || overrides.last_updated || overrides.updated_at || now;

  return {
    id: conversationId,
    conversationId,
    conversation_id: conversationId,
    title: overrides.title || "New chat",
    createdAt,
    created_at: createdAt,
    updatedAt,
    last_updated: updatedAt,
    messages: overrides.messages || [],
    source: overrides.source || "local",
  };
}

export function createLocalChatSession(overrides = {}) {
  const now = new Date().toISOString();
  const sessionId = overrides.id || createLocalSessionId();
  const createdAt = overrides.createdAt || overrides.created_at || now;
  const updatedAt = overrides.updatedAt || overrides.last_updated || overrides.updated_at || now;
  const conversationId = overrides.conversationId || overrides.conversation_id || "";

  return {
    id: sessionId,
    conversationId,
    conversation_id: conversationId,
    title: overrides.title || "New chat",
    createdAt,
    created_at: createdAt,
    updatedAt,
    last_updated: updatedAt,
    messages: overrides.messages || [],
    source: "local",
  };
}

export function createInitialChatState() {
  const session = createLocalChatSession();

  return {
    sessions: [session],
    activeSessionId: session.id,
    uploadedDocuments: [],
    dismissedDocumentIds: [],
    historyHydrated: false,
  };
}

function normalizeState(parsed) {
  if (!parsed || !Array.isArray(parsed.sessions) || parsed.sessions.length === 0) {
    return createInitialChatState();
  }

  const sessions = withSortedSessions(
    parsed.sessions.map((session) => {
      const normalizedSession =
        session?.source === "local" || String(session?.id || "").startsWith("local-")
          ? createLocalChatSession(session)
          : createChatSession(session);

      return {
        ...normalizedSession,
        id: normalizedSession.id || session.id || uniqueId("chat"),
        messages: Array.isArray(session.messages)
          ? session.messages.map((message) => createChatMessage(message))
          : [],
      };
    })
  );

  const activeSessionId =
    sessions.find((session) => session.id === parsed.activeSessionId)?.id ||
    sessions[0].id;

  return {
    sessions,
    activeSessionId,
    uploadedDocuments: Array.isArray(parsed.uploadedDocuments)
      ? parsed.uploadedDocuments
      : [],
    dismissedDocumentIds: Array.isArray(parsed.dismissedDocumentIds)
      ? parsed.dismissedDocumentIds
      : [],
    historyHydrated: Boolean(parsed.historyHydrated),
  };
}

export function loadChatState(user, scope) {
  const storageKey = getChatStorageKey(user, scope);
  const raw = localStorage.getItem(storageKey);

  if (!raw) {
    return createInitialChatState();
  }

  try {
    return normalizeState(JSON.parse(raw));
  } catch {
    localStorage.removeItem(storageKey);
    return createInitialChatState();
  }
}

export function saveChatState(user, state, scope) {
  localStorage.setItem(getChatStorageKey(user, scope), JSON.stringify(state));
}

export function ensureActiveSession(state) {
  if (!state.sessions.length) {
    return createInitialChatState();
  }

  if (state.sessions.some((session) => session.id === state.activeSessionId)) {
    return state;
  }

  return {
    ...state,
    activeSessionId: state.sessions[0].id,
  };
}

export function createNewSessionState(state) {
  const session = createLocalChatSession();

  return {
    ...state,
    sessions: withSortedSessions([session, ...state.sessions]),
    activeSessionId: session.id,
  };
}

export function promoteSessionToConversation(state, sessionId, conversationId) {
  if (!conversationId) {
    return state;
  }

  const targetSession = state.sessions.find((session) => session.id === sessionId);

  if (!targetSession) {
    return state;
  }

  const nextSessionId = targetSession.id === conversationId ? targetSession.id : conversationId;
  const duplicateSession = state.sessions.find(
    (session) => session.id === nextSessionId && session.id !== targetSession.id
  );

  const sessions = withSortedSessions(
    state.sessions
      .filter((session) => session.id !== duplicateSession?.id)
      .map((session) => {
        if (session.id !== sessionId) {
          return session;
        }

        return createChatSession({
          ...session,
          id: nextSessionId,
          conversationId,
          conversation_id: conversationId,
          source: "history",
        });
      })
  );

  return {
    ...state,
    sessions,
    activeSessionId:
      state.activeSessionId === sessionId ? nextSessionId : state.activeSessionId,
  };
}

export function renameSession(state, sessionId, title) {
  const nextTitle = getSessionTitleFromText(title);

  return {
    ...state,
    sessions: state.sessions.map((session) =>
      session.id === sessionId
        ? {
            ...session,
            title: nextTitle,
            updatedAt: new Date().toISOString(),
            last_updated: new Date().toISOString(),
          }
        : session
    ),
  };
}

function sessionHasInFlightMessages(session) {
  return (session?.messages || []).some(
    (message) =>
      message.role === "assistant" &&
      !["complete", "error"].includes(message.status || "complete")
  );
}

export function deleteSession(state, sessionId) {
  const sessions = state.sessions.filter((session) => session.id !== sessionId);

  if (!sessions.length) {
    return createInitialChatState();
  }

  return {
    ...state,
    sessions: withSortedSessions(sessions),
    activeSessionId:
      state.activeSessionId === sessionId ? sessions[0].id : state.activeSessionId,
  };
}

export function updateSession(state, sessionId, updater) {
  const sessions = state.sessions.map((session) => {
    if (session.id !== sessionId) {
      return session;
    }

    const updated = updater(session);
    const updatedAt = updated.updatedAt || updated.last_updated || new Date().toISOString();

    return {
      ...updated,
      updatedAt,
      last_updated: updatedAt,
    };
  });

  return {
    ...state,
    sessions: withSortedSessions(sessions),
  };
}

export function appendMessages(state, sessionId, messages) {
  return updateSession(state, sessionId, (session) => {
    const nextMessages = [...session.messages, ...messages];
    const firstUserMessage = nextMessages.find((message) => message.role === "user");

    return {
      ...session,
      messages: nextMessages,
      title:
        session.title === "New chat" && firstUserMessage
          ? getSessionTitleFromText(firstUserMessage.content)
          : session.title,
      updatedAt:
        messages[messages.length - 1]?.timestamp || new Date().toISOString(),
    };
  });
}

export function updateMessage(state, sessionId, messageId, updater) {
  return updateSession(state, sessionId, (session) => ({
    ...session,
    messages: session.messages.map((message) =>
      message.id === messageId ? { ...message, ...updater(message) } : message
    ),
  }));
}

export function addUploadedDocument(state, documentOrFileName) {
  const now = new Date().toISOString();
  const normalized =
    typeof documentOrFileName === "string"
      ? {
          id: `upload:${documentOrFileName.toLowerCase()}`,
          documentId: documentOrFileName,
          name: documentOrFileName,
          origin: "upload",
          status: "ready",
          addedAt: now,
          lastReferencedAt: now,
        }
      : {
          id:
            documentOrFileName.backendDocumentId ??
            documentOrFileName.id ??
            `upload:${(documentOrFileName.name || documentOrFileName.filename || "document").toLowerCase()}`,
          backendDocumentId: documentOrFileName.backendDocumentId ?? null,
          documentId:
            documentOrFileName.documentId ||
            documentOrFileName.filename ||
            documentOrFileName.name ||
            "",
          name: documentOrFileName.name || documentOrFileName.filename || "Document",
          origin: documentOrFileName.origin || "upload",
          status: documentOrFileName.status || "ready",
          chunkCount: documentOrFileName.chunkCount,
          temporary: Boolean(documentOrFileName.temporary),
          isActionable: Boolean(documentOrFileName.isActionable),
          scopeLabel: documentOrFileName.scopeLabel || "",
          addedAt: documentOrFileName.addedAt || now,
          lastReferencedAt: documentOrFileName.lastReferencedAt || now,
        };

  return {
    ...state,
    uploadedDocuments: [
      normalized,
      ...state.uploadedDocuments.filter(
        (document) => document.id !== normalized.id
      ),
    ],
  };
}

export function dismissDocument(state, documentId) {
  return {
    ...state,
    dismissedDocumentIds: Array.from(
      new Set([...(state.dismissedDocumentIds || []), documentId])
    ),
  };
}

export function hydrateServerHistory(state, historyItems, options = {}) {
  const protectedConversationIds = new Set(
    [
      options.protectedConversationId,
      ...(Array.isArray(options.protectedConversationIds)
        ? options.protectedConversationIds
        : []),
    ].filter(Boolean)
  );
  const serverGroups = new Map();

  (historyItems || []).forEach((item) => {
    const conversationId = item.conversation_id || `legacy:${item.id}`;
    const existing = serverGroups.get(conversationId) || {
      id: conversationId,
      title: getSessionTitleFromText(item.conversation_title || item.question || "Recent history"),
      createdAt: item.created_at,
      updatedAt: item.created_at,
      messages: [],
      source: "history",
    };

    existing.title = getSessionTitleFromText(
      item.conversation_title || existing.title || item.question || "Recent history"
    );
    existing.updatedAt = item.created_at || existing.updatedAt;
    existing.messages.push(
      createChatMessage({
        id: `history-user-${item.id}`,
        role: "user",
        content: item.question,
        timestamp: item.created_at,
      }),
      createChatMessage({
        id: `history-assistant-${item.id}`,
        role: "assistant",
        content: item.answer,
        timestamp: item.created_at,
        sources: item.document_name ? [item.document_name] : [],
        documentName: item.document_name || "",
        pageNumber: item.page_number || null,
        highlightedPdfPath: item.highlighted_pdf_path || "",
        highlightBoxes: item.highlight_boxes || [],
      })
    );

    serverGroups.set(conversationId, existing);
  });

  const serverSessions = Array.from(serverGroups.values()).map((session) =>
    createChatSession({
      ...session,
      conversationId: session.id,
      source: "history",
    })
  );

  const serverIds = new Set(serverSessions.map((session) => session.id));
  const mergedSessions = [
    ...serverSessions.map((serverSession) => {
      const localSession = state.sessions.find(
        (session) =>
          session.id === serverSession.id || session.conversationId === serverSession.id
      );

      if (!localSession) {
        return serverSession;
      }

      if (
        protectedConversationIds.has(localSession.id) ||
        protectedConversationIds.has(localSession.conversationId)
      ) {
        return localSession;
      }

      const shouldKeepLocalMessages =
        sessionHasInFlightMessages(localSession) ||
        (localSession.source === "local" &&
          localSession.messages.length >= serverSession.messages.length);

      return createChatSession({
        ...localSession,
        ...serverSession,
        id:
          shouldKeepLocalMessages && localSession.source === "local"
            ? localSession.id
            : serverSession.id,
        conversationId: serverSession.id,
        conversation_id: serverSession.id,
        title: serverSession.title || localSession.title,
        messages: shouldKeepLocalMessages ? localSession.messages : serverSession.messages,
        source: shouldKeepLocalMessages ? localSession.source : "history",
      });
    }),
    ...state.sessions.filter(
      (session) => !serverIds.has(session.id) && !serverIds.has(session.conversationId)
    ),
  ];

  const sessions = withSortedSessions(mergedSessions.length ? mergedSessions : state.sessions);
  const activeSessionId =
    sessions.find((session) => session.id === state.activeSessionId)?.id || sessions[0]?.id || "";

  return {
    ...state,
    sessions,
    activeSessionId,
    historyHydrated: true,
  };
}

export function searchSessions(sessions, term) {
  const query = (term || "").trim().toLowerCase();

  if (!query) {
    return sessions;
  }

  return sessions.filter((session) => {
    const text = [
      session.title,
      ...session.messages.map((message) => message.content),
    ]
      .join(" ")
      .toLowerCase();

    return text.includes(query);
  });
}

export function getSessionPreview(session) {
  const firstAssistantMessage = session.messages.find(
    (message) => message.role === "assistant" && message.content
  );

  const previewText =
    firstAssistantMessage?.content ||
    session.messages.find((message) => message.role === "user")?.content ||
    "Start a new conversation.";

  return previewText.length > 88
    ? `${previewText.slice(0, 88).trim()}...`
    : previewText;
}

export function getFirstQuestionPreview(session) {
  const firstUserMessage = (session?.messages || []).find((message) => message.role === "user");
  const previewText = firstUserMessage?.content || session?.title || "New chat";

  return previewText.length > 72
    ? `${previewText.slice(0, 72).trim()}...`
    : previewText;
}

export function getSessionContextLabel(session) {
  const contextMessage = [...(session?.messages || [])]
    .reverse()
    .find(
      (message) =>
        message.documentName ||
        message.documentId ||
        (Array.isArray(message.sources) && message.sources.length > 0)
    );

  if (!contextMessage) {
    return "";
  }

  return (
    contextMessage.documentName ||
    getSourceDisplayText(contextMessage.sources?.[0]) ||
    contextMessage.documentId ||
    ""
  );
}

export function getDocumentInventory(state) {
  const documents = new Map();

  (state.uploadedDocuments || []).forEach((document) => {
    documents.set(document.id, {
      ...document,
      pageNumber: null,
      references: 0,
    });
  });

  state.sessions.forEach((session) => {
    session.messages.forEach((message) => {
      const referencedNames = [
        ...(message.documentName ? [message.documentName] : []),
        ...(message.sources || []).map(getSourceDisplayText).filter(Boolean),
      ];

      referencedNames.forEach((name) => {
        const docName = name.split(/[\\/]/).pop();
        const docId = `reference:${docName.toLowerCase()}`;
        const existing = documents.get(docId);

        documents.set(docId, {
          id: docId,
          name: docName,
          origin: existing?.origin || "reference",
          documentId: existing?.documentId || docName,
          addedAt: existing?.addedAt || message.timestamp,
          lastReferencedAt: message.timestamp,
          pageNumber: message.pageNumber || existing?.pageNumber || null,
          references: (existing?.references || 0) + 1,
        });
      });
    });
  });

  return Array.from(documents.values())
    .filter((document) => !(state.dismissedDocumentIds || []).includes(document.id))
    .sort(
      (left, right) =>
        new Date(right.lastReferencedAt || right.addedAt).getTime() -
        new Date(left.lastReferencedAt || left.addedAt).getTime()
    );
}

export function loadAllPersistedChatStates() {
  if (typeof window === "undefined" || !window.localStorage) {
    return [];
  }

  const records = [];

  for (let index = 0; index < window.localStorage.length; index += 1) {
    const key = window.localStorage.key(index);

    if (!key || !key.startsWith(`${CHAT_STORAGE_PREFIX}:`)) {
      continue;
    }

    try {
      const value = window.localStorage.getItem(key);
      const userKey = key.slice(`${CHAT_STORAGE_PREFIX}:`.length);
      records.push({
        userKey,
        state: normalizeState(JSON.parse(value || "{}")),
      });
    } catch {
      // Ignore malformed local analytics records.
    }
  }

  return records;
}
