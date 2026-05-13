import { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext";
import Sidebar from "./Sidebar";
import EmployeeChat from "../pages/EmployeeChat";
import CommandPalette from "../ui/CommandPalette";
import KeyboardShortcutsPanel from "../ui/KeyboardShortcutsPanel";
import {
  appendMessages,
  createChatMessage,
  createInitialChatState,
  dismissDocument,
  ensureActiveSession,
  getDocumentInventory,
  hydrateServerHistory,
  loadChatState,
  saveChatState,
  updateMessage,
} from "../services/chatService";
import {
  askPolicyQuestion,
  getChatHistory,
  getPolicyErrorMessage,
} from "../services/policyService";
import { createRequest, loadRequests, saveRequests } from "../services/portalService";
import {
  buildDocumentUsage,
  buildMetrics,
  buildQueryTrend,
  buildRecentActivity,
  buildRequestBreakdown,
} from "../dashboard/portalUtils";
import PortalOverview from "../dashboard/PortalOverview";
import UploadWorkspace from "../documents/UploadWorkspace";
import DocumentLibrary from "../documents/DocumentLibrary";
import EmployeeRequests from "../employee/EmployeeRequests";
import AdminWorkbench from "../admin/AdminWorkbench";
import HRInsights from "../hr/HRInsights";
import ProfileOverview from "../dashboard/ProfileOverview";
import Topbar from "./Topbar";
import { getDocuments, normalizeDocumentRecord } from "../services/documentService";
import { getAdminAnalytics, getHrAnalytics } from "../services/analyticsService";

const SIDEBAR_STORAGE_KEY = "docktalk-sidebar-collapsed";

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

function ToastStack({ toasts }) {
  return (
    <div className="toastStack">
      {toasts.map((toast) => (
        <div
          key={toast.id}
          className={`toastItem ${toast.type === "error" ? "toastItemError" : "toastItemSuccess"}`}
        >
          {toast.message}
        </div>
      ))}
    </div>
  );
}

function findActiveSession(state) {
  return state.sessions.find((session) => session.id === state.activeSessionId) || state.sessions[0];
}

export default function AppLayout({ portal = "employee", initialSection = "dashboard" }) {
  const { user } = useAuth();
  const navigate = useNavigate();
  const [chatState, setChatState] = useState(createInitialChatState);
  const [requests, setRequests] = useState([]);
  const [globalSearch, setGlobalSearch] = useState("");
  const [searchScope, setSearchScope] = useState("all");
  const [activeDocumentId, setActiveDocumentId] = useState("");
  const [isBusy, setIsBusy] = useState(false);
  const [hydrated, setHydrated] = useState(false);
  const [toasts, setToasts] = useState([]);
  const [liveDocuments, setLiveDocuments] = useState([]);
  const [liveAnalytics, setLiveAnalytics] = useState({});
  const [sidebarCollapsed, setSidebarCollapsed] = useState(
    () => localStorage.getItem(SIDEBAR_STORAGE_KEY) === "true"
  );
  const [activeSection, setActiveSection] = useState(initialSection);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [shortcutsOpen, setShortcutsOpen] = useState(false);

  useEffect(() => {
    if (!user) {
      return;
    }

    const loadedState = loadChatState(user);
    const inventory = getDocumentInventory(loadedState);

    setChatState(loadedState);
    setRequests(loadRequests(user));
    setActiveDocumentId(inventory[0]?.documentId || "");
    setHydrated(true);
  }, [user]);

  useEffect(() => {
    setActiveSection(initialSection);
  }, [initialSection]);

  useEffect(() => {
    if (!user || !hydrated) {
      return;
    }

    saveChatState(user, chatState);
  }, [chatState, hydrated, user]);

  useEffect(() => {
    if (!user || !hydrated) {
      return;
    }

    saveRequests(user, requests);
  }, [hydrated, requests, user]);

  useEffect(() => {
    localStorage.setItem(SIDEBAR_STORAGE_KEY, String(sidebarCollapsed));
  }, [sidebarCollapsed]);

  // Global keyboard shortcuts: Cmd/Ctrl+K = palette, ? = shortcuts help
  useEffect(() => {
    function handleGlobalKey(event) {
      const tag = document.activeElement?.tagName;
      const isTyping = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";

      if ((event.metaKey || event.ctrlKey) && event.key === "k") {
        event.preventDefault();
        setPaletteOpen((o) => !o);
        return;
      }

      if (event.key === "?" && !isTyping) {
        event.preventDefault();
        setShortcutsOpen((o) => !o);
      }
    }

    document.addEventListener("keydown", handleGlobalKey);
    return () => document.removeEventListener("keydown", handleGlobalKey);
  }, []);

  useEffect(() => {
    if (!user) {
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
          pushToast({
            type: "error",
            message: getPolicyErrorMessage(error, "Unable to load chat history."),
          });
        }
      });

    return () => {
      disposed = true;
    };
  }, [user]);

  useEffect(() => {
    if (!user?.token) {
      return;
    }

    let disposed = false;
    let refreshTimer;

    const refreshDocuments = () => {
      getDocuments()
        .then((items) => {
          if (!disposed) {
            setLiveDocuments(items);
          }
        })
        .catch(() => {
          if (!disposed) {
            setLiveDocuments([]);
          }
        });
    };

    refreshDocuments();
    refreshTimer = window.setInterval(refreshDocuments, 5000);

    return () => {
      disposed = true;
      window.clearInterval(refreshTimer);
    };
  }, [user?.token]);

  useEffect(() => {
    if (!user?.token || (portal !== "admin" && portal !== "hr")) {
      if (portal !== "admin" && portal !== "hr") {
        setLiveAnalytics({});
      }
      return;
    }

    let disposed = false;
    const analyticsRequest = portal === "admin" ? getAdminAnalytics() : getHrAnalytics();

    analyticsRequest
      .then((payload) => {
        if (!disposed) {
          setLiveAnalytics(payload || {});
        }
      })
      .catch(() => {
        if (!disposed) {
          setLiveAnalytics({});
        }
      });

    return () => {
      disposed = true;
    };
  }, [portal, user?.token]);

  function pushToast(toast) {
    const id = `${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
    setToasts((current) => [...current, { ...toast, id }]);

    window.setTimeout(() => {
      setToasts((current) => current.filter((toastItem) => toastItem.id !== id));
    }, 4200);
  }

  const safeState = useMemo(() => ensureActiveSession(chatState), [chatState]);
  const activeSession = useMemo(() => findActiveSession(safeState), [safeState]);
  const localDocuments = useMemo(() => getDocumentInventory(safeState), [safeState]);
  const documents = useMemo(() => {
    const merged = new Map();

    [...localDocuments, ...liveDocuments].forEach((document) => {
      if (!document?.id) {
        return;
      }

      merged.set(document.id, {
        ...merged.get(document.id),
        ...document,
      });
    });

    return Array.from(merged.values());
  }, [liveDocuments, localDocuments]);
  const filteredDocuments = useMemo(() => {
    if (!globalSearch.trim()) {
      return documents;
    }

    const query = globalSearch.toLowerCase();
    return documents.filter((document) => document.name.toLowerCase().includes(query));
  }, [documents, globalSearch]);
  const activeDocument = useMemo(
    () => documents.find((document) => document.documentId === activeDocumentId) || null,
    [activeDocumentId, documents]
  );
  const filteredMessages = useMemo(() => {
    if (!globalSearch.trim()) {
      return activeSession?.messages || [];
    }

    const query = globalSearch.toLowerCase();
    return (activeSession?.messages || []).filter((message) => {
      const content =
        `${message.content} ${sourcesToSearchText(message.sources)} ${message.documentName || ""} ${message.documentId || ""}`
          .toLowerCase();
      return content.includes(query);
    });
  }, [activeSession, globalSearch]);

  useEffect(() => {
    if (activeDocumentId || !documents.length) {
      return;
    }

    setActiveDocumentId(documents[0].documentId || "");
  }, [activeDocumentId, documents]);

  const metrics = useMemo(
    () => {
      const baseMetrics = buildMetrics({ documents, sessions: safeState.sessions, requests });

      if (portal === "admin") {
        return [
          { label: "Total users", value: liveAnalytics.total_users ?? baseMetrics[0]?.value ?? 0, tone: "blue" },
          { label: "Total documents", value: liveAnalytics.total_documents ?? documents.length, tone: "teal" },
          { label: "Total queries", value: liveAnalytics.total_queries ?? 0, tone: "purple" },
        ];
      }

      if (portal === "hr") {
        return [
          { label: "Active employees", value: liveAnalytics.active_employees ?? 0, tone: "blue" },
          { label: "Query frequency", value: liveAnalytics.query_frequency ?? 0, tone: "teal" },
          { label: "Documents used", value: liveAnalytics.document_usage?.length ?? 0, tone: "purple" },
        ];
      }

      return baseMetrics;
    },
    [documents, liveAnalytics, portal, requests, safeState.sessions]
  );
  const queryTrend = useMemo(() => buildQueryTrend(safeState.sessions), [safeState.sessions]);
  const documentUsage = useMemo(() => buildDocumentUsage(documents), [documents]);
  const requestBreakdown = useMemo(() => buildRequestBreakdown(requests), [requests]);
  const recentActivity = useMemo(
    () => buildRecentActivity({ sessions: safeState.sessions, requests, documents }),
    [documents, requests, safeState.sessions]
  );

  const systemStatus = useMemo(() => {
    const processingRequests = requests.filter((request) => request.status !== "resolved").length;
    return processingRequests > 0 ? "Attention required" : "All systems operational";
  }, [requests]);

  const handleSend = async (value) => {
    const question = value.trim();

    if (!question || isBusy || !user?.token) {
      return;
    }

    const sessionId = activeSession?.id || safeState.activeSessionId;
    const payload = {
      question,
      scope: searchScope,
      documentId: activeDocument?.documentId || "",
    };
    const userMessage = createChatMessage({
      role: "user",
      content: question,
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

    setIsBusy(true);
    setChatState((current) =>
      appendMessages(
        ensureActiveSession(current),
        sessionId,
        [userMessage, assistantMessage]
      )
    );

    try {
      await askPolicyQuestion(
        payload,
        user.token,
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
            updateMessage(current, sessionId, assistantMessage.id, () => ({
              ...metadata,
            }))
          );
        }
      );

      setChatState((current) =>
        updateMessage(current, sessionId, assistantMessage.id, (message) => ({
          ...message,
          status: "complete",
        }))
      );
    } catch (error) {
      const message = getPolicyErrorMessage(
        error,
        "Unable to reach the policy assistant right now."
      );

      setChatState((current) =>
        updateMessage(current, sessionId, assistantMessage.id, () => ({
          content: message,
          status: "error",
        }))
      );

      pushToast({
        type: "error",
        message,
      });
    } finally {
      setIsBusy(false);
    }
  };

  const topbar = (
    <Topbar
      title="DockTalk Assistant"
      subtitle="Enterprise Document Intelligence Platform"
      systemStatus={systemStatus}
      searchValue={globalSearch}
      onSearchChange={setGlobalSearch}
      user={user}
      activeSection={activeSection}
      onOpenCommandPalette={() => setPaletteOpen(true)}
    />
  );

  const handleUploadSuccess = (response) => {
    const normalized = normalizeDocumentRecord({
      document_id: response.document_id,
      filename: response.filename,
      stored_filename: response.stored_filename,
      embedding_status: response.embedding_status,
      chunk_count: response.chunk_count,
      source_link: response.source_link,
      file_size: response.file_size,
      vector_collection: response.vector_collection,
      document_type: portal === "employee" ? "user_upload" : "policy",
      upload_date: new Date().toISOString(),
    });

    setLiveDocuments((current) => [
      normalized,
      ...current.filter((document) => document.id !== normalized.id),
    ]);

    setChatState((current) => ({
      ...current,
      uploadedDocuments: [
        normalized,
        ...current.uploadedDocuments.filter(
          (document) => document.id !== normalized.id
        ),
      ],
    }));
  };

  const adminQuickActions = [
    { label: "Test Policy Search", prompt: "Test policy search by summarizing the most relevant indexed policy for employee leave." },
    { label: "Check Document Coverage", prompt: "Check document coverage for leave, reimbursement, and remote work across indexed documents." },
    { label: "Recent Queries", prompt: "Based on indexed policies, what topics are users most likely to ask about recently?" },
  ];

  const adminSectionPaths = {
    dashboard: "/admin",
    assistant: "/admin/assistant",
    analytics: "/admin/analytics",
  };

  const renderSection = () => {
    switch (activeSection) {
      case "dashboard":
        return (
          <>
            {topbar}
            <PortalOverview
              portalTitle={portal.toUpperCase()}
              metrics={metrics}
              queryTrend={queryTrend}
              documentUsage={documentUsage}
              requestBreakdown={requestBreakdown}
              recentActivity={recentActivity}
            />
          </>
        );
      case "assistant":
        return (
          <>
            {topbar}
            <EmployeeChat
              role={portal}
              session={activeSession}
              messages={filteredMessages}
              busy={isBusy}
              onSend={handleSend}
              searchScope={searchScope}
              onChangeScope={setSearchScope}
              activeDocument={activeDocument}
              documents={filteredDocuments}
              onSelectDocument={(documentId) => {
                setActiveDocumentId(documentId);
                setSearchScope("my-document");
              }}
              searchValue={globalSearch}
              onOpenUpload={() => setActiveSection("upload")}
              canUpload={portal === "admin" || portal === "hr"}
              quickActions={portal === "admin" ? adminQuickActions : []}
            />
          </>
        );
      case "queries":
        return (
          <>
            {topbar}
            <PortalOverview
              portalTitle="Queries"
              metrics={metrics}
              queryTrend={queryTrend}
              documentUsage={documentUsage}
              requestBreakdown={requestBreakdown}
              recentActivity={recentActivity.filter((item) => item.kind === "query")}
            />
          </>
        );
      case "upload":
        return (
          <>
            {topbar}
            <UploadWorkspace
              title={portal === "employee" ? "Upload employee document" : "Upload enterprise policy"}
              description="Preserves the existing backend upload and processing workflow."
              onUploadSuccess={handleUploadSuccess}
              onToast={pushToast}
            />
          </>
        );
      case "requests":
      case "services":
        return (
          <>
            {topbar}
            <EmployeeRequests
              requests={requests}
              onSubmitRequest={(payload) => {
                const request = createRequest({ ...payload, user });
                setRequests((current) => [request, ...current]);
                pushToast({
                  type: "success",
                  message: `${payload.type} request submitted.`,
                });
              }}
            />
          </>
        );
      case "profile":
        return (
          <>
            {topbar}
            <ProfileOverview
              user={user}
              queryCount={safeState.sessions.reduce(
                (count, session) => count + session.messages.filter((message) => message.role === "user").length,
                0
              )}
              documentCount={documents.length}
              lastActivity={recentActivity[0]?.createdAt
                ? new Date(recentActivity[0].createdAt).toLocaleString([], {
                    month: "short",
                    day: "numeric",
                    hour: "numeric",
                    minute: "2-digit",
                  })
                : "No activity yet"}
            />
          </>
        );
      case "library":
        return (
          <>
            {topbar}
            <DocumentLibrary
              documents={filteredDocuments}
              onView={(document) =>
                pushToast({
                  type: "success",
                  message: `${document.name} is available in the document library.`,
                })
              }
              onReprocess={(document) =>
                pushToast({
                  type: "success",
                  message: `Reprocess for ${document.name} uses the current backend upload/index flow.`,
                })
              }
              onDelete={(documentId) => {
                setChatState((current) => dismissDocument(current, documentId));
                pushToast({
                  type: "success",
                  message: "Document hidden from the current dashboard view.",
                });
              }}
            />
          </>
        );
      case "system":
      case "settings":
        return (
          <>
            {topbar}
            <AdminWorkbench
              documents={documents}
              onAction={(action) =>
                pushToast({
                  type: "success",
                  message:
                    action === "rebuild"
                      ? "Current backend rebuilds embeddings during uploads and startup sync."
                      : "System health reflects the live API and document state.",
                })
              }
            />
          </>
        );
      case "analytics":
      case "impact":
      case "reports":
        return (
          <>
            {topbar}
            <HRInsights
              requests={requests}
              queryTrend={queryTrend}
              documentUsage={documentUsage}
              requestBreakdown={requestBreakdown}
              recentActivity={recentActivity}
            />
          </>
        );
      default:
        return (
          <>
            {topbar}
            <PortalOverview
              portalTitle={portal.toUpperCase()}
              metrics={metrics}
              queryTrend={queryTrend}
              documentUsage={documentUsage}
              requestBreakdown={requestBreakdown}
              recentActivity={recentActivity}
            />
          </>
        );
    }
  };

  return (
    <div className={`docktalkApp ${sidebarCollapsed ? "docktalkAppCollapsed" : ""}`}>
      <Sidebar
        portal={portal}
        collapsed={sidebarCollapsed}
        activeSection={activeSection}
        onToggleCollapse={() => setSidebarCollapsed((current) => !current)}
        sectionPaths={portal === "admin" ? adminSectionPaths : {}}
        onSelectSection={(sectionId) => {
          setActiveSection(sectionId);

          if (portal === "admin" && adminSectionPaths[sectionId]) {
            navigate(adminSectionPaths[sectionId]);
          }
        }}
      />

      <main className="docktalkContent">
        <div className="docktalkContentInner">{renderSection()}</div>
      </main>

      <ToastStack toasts={toasts} />

      <CommandPalette
        open={paletteOpen}
        onClose={() => setPaletteOpen(false)}
        onNavigate={(sectionId) => {
          setActiveSection(sectionId);

          if (portal === "admin" && adminSectionPaths[sectionId]) {
            navigate(adminSectionPaths[sectionId]);
          }
        }}
      />

      <KeyboardShortcutsPanel
        open={shortcutsOpen}
        onClose={() => setShortcutsOpen(false)}
      />
    </div>
  );
}
