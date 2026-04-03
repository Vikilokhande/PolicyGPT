import { useEffect, useMemo, useState } from "react";
import { useAuth } from "../context/AuthContext";
import {
  appendMessages,
  createChatMessage,
  createInitialChatState,
  createNewSessionState,
  deleteSession,
  dismissDocument,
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
import Sidebar from "./Sidebar";
import ChatWindow from "./ChatWindow";
import UploadPanel from "./UploadPanel";
import DocumentPanel from "./DocumentPanel";

function findSession(state, sessionId) {
  return state.sessions.find((session) => session.id === sessionId) || state.sessions[0];
}

export default function DashboardLayout({ title, subtitle }) {
  const { user } = useAuth();
  const [chatState, setChatState] = useState(createInitialChatState);
  const [draft, setDraft] = useState("");
  const [searchTerm, setSearchTerm] = useState("");
  const [isBusy, setIsBusy] = useState(false);
  const [isHydrating, setIsHydrating] = useState(true);
  const [toasts, setToasts] = useState([]);

  useEffect(() => {
    if (!user) {
      return;
    }

    setChatState(loadChatState(user));
    setIsHydrating(false);
  }, [user]);

  useEffect(() => {
    if (!user || isHydrating) {
      return;
    }

    saveChatState(user, chatState);
  }, [chatState, isHydrating, user]);

  useEffect(() => {
    if (!user) {
      return;
    }

    let cancelled = false;

    getChatHistory()
      .then((items) => {
        if (cancelled) {
          return;
        }

        setChatState((current) => hydrateServerHistory(current, items));
      })
      .catch((error) => {
        if (cancelled) {
          return;
        }

        enqueueToast({
          type: "error",
          message: getPolicyErrorMessage(error, "Unable to load chat history."),
        });
      });

    return () => {
      cancelled = true;
    };
  }, [user]);

  function enqueueToast(toast) {
    const id = `${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
    setToasts((current) => [...current, { ...toast, id }]);

    window.setTimeout(() => {
      setToasts((current) => current.filter((item) => item.id !== id));
    }, 4000);
  }

  const stableState = useMemo(() => ensureActiveSession(chatState), [chatState]);
  const activeSession = findSession(stableState, stableState.activeSessionId);
  const documents = useMemo(
    () => getDocumentInventory(stableState),
    [stableState]
  );

  const handleNewChat = () => {
    setChatState((current) => createNewSessionState(ensureActiveSession(current)));
    setDraft("");
    setSearchTerm("");
  };

  const handleSend = async (text) => {
    const question = text.trim();

    if (!question || isBusy || !user?.token) {
      return;
    }

    const targetSessionId = activeSession?.id || stableState.activeSessionId;
    const userMessage = createChatMessage({
      role: "user",
      content: question,
    });
    const assistantMessage = createChatMessage({
      role: "assistant",
      content: "",
      status: "streaming",
    });

    setDraft("");
    setIsBusy(true);
    setChatState((current) =>
      appendMessages(
        ensureActiveSession(current),
        targetSessionId,
        [userMessage, assistantMessage]
      )
    );

    try {
      await askPolicyQuestion(
        question,
        user.token,
        (partialAnswer) => {
          setChatState((current) =>
            updateMessage(current, targetSessionId, assistantMessage.id, () => ({
              content: partialAnswer,
              status: "streaming",
            }))
          );
        },
        (metadata) => {
          setChatState((current) =>
            updateMessage(current, targetSessionId, assistantMessage.id, () => ({
              ...metadata,
            }))
          );
        }
      );

      try {
        const metadata = await getPolicySources(question);

        setChatState((current) =>
          updateMessage(current, targetSessionId, assistantMessage.id, (message) => ({
            sources: metadata.sources?.length ? metadata.sources : message.sources,
            documentName: metadata.documentName || message.documentName,
            pageNumber: metadata.pageNumber || message.pageNumber,
            highlightedPdfPath:
              metadata.highlightedPdfPath || message.highlightedPdfPath,
            highlightBoxes:
              metadata.highlightBoxes?.length
                ? metadata.highlightBoxes
                : message.highlightBoxes,
            status: "complete",
          }))
        );
      } catch (metadataError) {
        setChatState((current) =>
          updateMessage(current, targetSessionId, assistantMessage.id, () => ({
            status: "complete",
          }))
        );

        enqueueToast({
          type: "error",
          message: getPolicyErrorMessage(
            metadataError,
            "Answer returned, but source details could not be loaded."
          ),
        });
      }
    } catch (error) {
      const message = getPolicyErrorMessage(
        error,
        "Unable to reach the policy assistant right now."
      );

      setChatState((current) =>
        updateMessage(current, targetSessionId, assistantMessage.id, () => ({
          content: message,
          status: "error",
        }))
      );

      enqueueToast({
        type: "error",
        message,
      });
    } finally {
      setIsBusy(false);
    }
  };

  return (
    <div className="dashboardShell">
      <Sidebar
        sessions={stableState.sessions}
        activeSessionId={stableState.activeSessionId}
        searchTerm={searchTerm}
        onSearchChange={setSearchTerm}
        onNewChat={handleNewChat}
        onSelectSession={(sessionId) => setChatState((current) => ({
          ...current,
          activeSessionId: sessionId,
        }))}
        onRenameSession={(sessionId, nextTitle) =>
          setChatState((current) => renameSession(current, sessionId, nextTitle))
        }
        onDeleteSession={(sessionId) =>
          setChatState((current) => deleteSession(current, sessionId))
        }
      />

      <ChatWindow
        title={title}
        subtitle={subtitle}
        session={activeSession}
        draft={draft}
        onDraftChange={setDraft}
        onSend={handleSend}
        onUsePrompt={(prompt) => setDraft(prompt)}
        isBusy={isBusy}
      />

      <aside className="dashboardTools">
        <UploadPanel
          onUploadSuccess={(response) => {
            setChatState((current) => ({
              ...current,
              uploadedDocuments: [
                {
                  id: `upload:${response.filename.toLowerCase()}`,
                  name: response.filename,
                  origin: "upload",
                  addedAt: new Date().toISOString(),
                  lastReferencedAt: new Date().toISOString(),
                },
                ...current.uploadedDocuments.filter(
                  (document) =>
                    document.id !== `upload:${response.filename.toLowerCase()}`
                ),
              ],
            }));
          }}
          onToast={enqueueToast}
        />
        <DocumentPanel
          documents={documents}
          onRemoveDocument={(documentId) =>
            setChatState((current) => dismissDocument(current, documentId))
          }
        />
      </aside>

      <div className="toastRegion">
        {toasts.map((toast) => (
          <div
            key={toast.id}
            className={`toastMessage ${
              toast.type === "error" ? "toastMessageError" : "toastMessageSuccess"
            }`}
          >
            {toast.message}
          </div>
        ))}
      </div>
    </div>
  );
}
