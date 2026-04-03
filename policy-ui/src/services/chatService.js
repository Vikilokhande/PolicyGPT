export const CHAT_STORAGE_PREFIX = "policygpt-chat-state";

function uniqueId(prefix) {
  return `${prefix}_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
}

function withSortedSessions(sessions) {
  return sessions
    .slice()
    .sort(
      (left, right) =>
        new Date(right.updatedAt).getTime() - new Date(left.updatedAt).getTime()
    );
}

export function getChatStorageKey(user) {
  const userKey = user?.employee_id || user?.username || "anonymous";
  return `${CHAT_STORAGE_PREFIX}:${userKey}`;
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

export function createInitialChatState() {
  const session = createChatSession();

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
    parsed.sessions.map((session) => ({
      ...createChatSession(session),
      id: session.id || uniqueId("chat"),
      messages: Array.isArray(session.messages)
        ? session.messages.map((message) => createChatMessage(message))
        : [],
    }))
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

export function loadChatState(user) {
  const storageKey = getChatStorageKey(user);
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

export function saveChatState(user, state) {
  localStorage.setItem(getChatStorageKey(user), JSON.stringify(state));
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
  const session = createChatSession();

  return {
    ...state,
    sessions: withSortedSessions([session, ...state.sessions]),
    activeSessionId: session.id,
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
          }
        : session
    ),
  };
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
            documentOrFileName.id ||
            `upload:${(documentOrFileName.name || documentOrFileName.filename || "document").toLowerCase()}`,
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

export function hydrateServerHistory(state, historyItems) {
  if (state.historyHydrated) {
    return ensureActiveSession(state);
  }

  const hasLocalMessages = state.sessions.some((session) => session.messages.length > 0);

  if (hasLocalMessages || !historyItems?.length) {
    return {
      ...state,
      historyHydrated: true,
    };
  }

  const importedMessages = historyItems.flatMap((item) => [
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
    }),
  ]);

  const importedSession = createChatSession({
    id: "history-import",
    title: getSessionTitleFromText(historyItems[0]?.question || "Recent history"),
    createdAt: historyItems[0]?.created_at,
    updatedAt: historyItems[historyItems.length - 1]?.created_at,
    messages: importedMessages,
    source: "history",
  });

  return {
    ...state,
    sessions: withSortedSessions([
      importedSession,
      ...state.sessions.filter((session) => session.messages.length > 0),
    ]),
    activeSessionId: importedSession.id,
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
    contextMessage.sources?.[0] ||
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
        ...(message.sources || []),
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
