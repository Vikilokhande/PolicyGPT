import { Suspense, lazy, useEffect, useState } from "react";
import { Navigate, Route, Routes, useLocation, useNavigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext";
import WorkspaceShell from "../layout/WorkspaceShell";
import ToastViewport from "../layout/ToastViewport";
import useAssistantWorkspace from "../hooks/useAssistantWorkspace";
import { buildAnalyticsSnapshot } from "../services/analyticsService";
import { updateHrRequestStatus } from "../services/hrService";

const EmployeeChat = lazy(() => import("./EmployeeChat"));
const PolicyManagement = lazy(() => import("./PolicyManagement"));
const CompanyDocumentsPage = lazy(() => import("./CompanyDocumentsPage"));
const UserAnalytics = lazy(() => import("./UserAnalytics"));
const QueriesPage = lazy(() => import("./QueriesPage"));
const AdminRequestsPage = lazy(() => import("./AdminRequestsPage"));
const AdminSettingsPage = lazy(() => import("./AdminSettingsPage"));
const ProfilePage = lazy(() => import("./ProfilePage"));

export default function AdminDashboard() {
  const { user, token } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const assistant = useAssistantWorkspace({
    user,
    token,
    role: "admin",
  });
  const { startNewChat } = assistant;
  const [analyticsRevision, setAnalyticsRevision] = useState(0);
  const [snapshot, setSnapshot] = useState(() => buildAnalyticsSnapshot());

  useEffect(() => {
    const timer = window.setTimeout(() => {
      setAnalyticsRevision((current) => current + 1);
    }, 0);

    return () => window.clearTimeout(timer);
  }, [assistant.documents, assistant.sessions]);

  useEffect(() => {
    setSnapshot(buildAnalyticsSnapshot());
  }, [analyticsRevision]);

  useEffect(() => {
    if (!user?.id || !token) {
      return;
    }

    const bootKey = `docktalk-chat-boot:admin:${user.id}`;

    if (sessionStorage.getItem(bootKey) === token) {
      return;
    }

    sessionStorage.setItem(bootKey, token);
    startNewChat();
    navigate("/admin/chat", { replace: true });
  }, [navigate, startNewChat, token, user?.id]);

  function handlePolicyUpload(document) {
    assistant.handleUploadComplete(document, {
      scope: document.temporary ? "my-document" : "company",
      message: `${document.name} uploaded successfully as a ${document.temporary ? "temporary" : "permanent"} document. Embedding will continue in the background.`,
    });
    setAnalyticsRevision((current) => current + 1);
  }

  async function handleRequestStatusChange(requestId, status) {
    try {
      await updateHrRequestStatus(requestId, status, token);
      assistant.pushToast(`Request moved to ${status.replace("_", " ")}.`);
      setAnalyticsRevision((current) => current + 1);
    } catch {
      assistant.pushToast("Failed to update request status.", "error");
    }
  }

  const sidebarSections = [
    {
      title: "Assistant",
      items: [{ label: "Chat", to: "/admin/chat", icon: "MessageSquare" }],
    },
    {
      title: "Management",
      items: [
        { label: "Policies", to: "/admin/policies", icon: "FileText" },
        { label: "Company Docs", to: "/admin/company-docs", icon: "Building2" },
        { label: "Users", to: "/admin/users", icon: "Users" },
        { label: "Requests", to: "/admin/requests", icon: "Briefcase" },
      ],
    },
  ];

  const accountItems = [
    { label: "Voice Assistant", to: "/voice", icon: "AudioLines", className: "sidebarLinkVoice" },
    { label: "Settings", to: "/admin/settings", icon: "Settings" },
    { label: "Profile", to: "/admin/profile", icon: "UserRound" },
  ];

  return (
    <>
      <WorkspaceShell
        appName="DockTalk Admin"
        workspaceName="Admin Workspace"
        sidebarSections={sidebarSections}
        accountItems={accountItems}
        headerTitle="Assistant Workspace"
        searchValue={assistant.searchValue}
        onSearchChange={assistant.setSearchValue}
        searchPlaceholder="Search policies, users, requests, or chat"
        statusLabel={assistant.statusLabel}
        user={user}
        history={{
          showHistory: true,
          sessions: assistant.sessions,
          activeSessionId: assistant.activeSession?.id,
          searchTerm: assistant.historySearch,
          onSearchChange: assistant.setHistorySearch,
          onSelectSession: (sessionId) => {
            assistant.selectSession(sessionId);
            navigate("/admin/chat");
          },
          onRenameSession: assistant.renameSession,
          onDeleteSession: assistant.deleteSession,
          onNewChat: () => {
            assistant.startNewChat();
            navigate("/admin/chat");
          },
        }}
        profileMenuItems={[
          { label: "Profile", onClick: () => navigate("/admin/profile") },
          { label: "Settings", onClick: () => navigate("/admin/settings") },
        ]}
      >
        <Suspense fallback={<div className="panelLoader">Loading page...</div>}>
          <Routes>
            <Route index element={<Navigate to="chat" replace />} />
            <Route path="analytics" element={<Navigate to="../chat" replace />} />
            <Route
              path="policies"
              element={
                <PolicyManagement
                  documents={Array.isArray(assistant.documents) ? assistant.documents.filter((document) => {
                    // "Policies" section = personal / user-uploaded docs only (NOT company policy docs)
                    if (document.origin === "reference") return false;
                    // Exclude company-scoped docs (document_type === "policy" / source_type === "company")
                    if (document.scopeLabel === "Company policy" || document.source_type === "company") return false;
                    return document.temporary || document.origin === "upload";
                  }) : []}
                  initialUploadFile={location.state?.uploadFile || null}
                  onUploadComplete={handlePolicyUpload}
                  onDocumentAction={assistant.runDocumentAction}
                  documentActionState={assistant.documentActionState}
                  searchValue={assistant.searchValue}
                />
              }
            />
            <Route
              path="users"
              element={<UserAnalytics users={snapshot.users} userActivity={snapshot.userActivity} />}
            />
            <Route
              path="queries"
              element={
                <QueriesPage
                  queries={snapshot.queries}
                  topQueries={snapshot.topQueries}
                  topTopics={snapshot.topTopics}
                  queryTrend={snapshot.queryTrend}
                />
              }
            />
            <Route
              path="requests"
              element={
                <AdminRequestsPage
                  token={token}
                />
              }
            />
            <Route
              path="chat"
              element={
                <EmployeeChat
                  role="admin"
                  session={assistant.activeSession}
                  messages={assistant.filteredMessages}
                  busy={assistant.busy}
                  workflowState={assistant.workspaceUiState}
                  onSend={assistant.sendMessage}
                  onInputFocus={assistant.notifyInputFocus}
                  onInputBlur={assistant.notifyInputBlur}
                  searchScope={assistant.searchScope}
                  onChangeScope={assistant.setSearchScope}
                  serviceMode={assistant.serviceMode}
                  onChangeServiceMode={assistant.setServiceMode}
                  activeDocument={assistant.activeDocument}
                  documents={assistant.filteredDocuments}
                  onSelectDocument={assistant.selectDocument}
                  searchValue={assistant.searchValue}
                  onOpenUpload={(file) =>
                    navigate("/admin/policies", {
                      state: file ? { uploadFile: file } : undefined,
                    })
                  }
                  canUpload
                  quickActions={[
                    {
                      label: "Leave coverage",
                      prompt: "Summarize the leave policy coverage across indexed company policies.",
                    },
                    {
                      label: "Travel rules",
                      prompt: "What policy documents cover travel reimbursement and approvals?",
                    },
                  ]}
                />
              }
            />
            <Route path="assistant" element={<Navigate to="../chat" replace />} />
            <Route
              path="company-docs"
              element={
                <CompanyDocumentsPage
                  token={token}
                  onUploadComplete={handlePolicyUpload}
                  onDocumentAction={assistant.runDocumentAction}
                  documentActionState={assistant.documentActionState}
                />
              }
            />
            <Route path="settings" element={<AdminSettingsPage snapshot={snapshot} />} />
            <Route
              path="profile"
              element={
                <ProfilePage
                  user={user}
                  documents={assistant.documents}
                  requests={snapshot.requests}
                  sessions={assistant.sessions}
                />
              }
            />
            <Route path="*" element={<Navigate to="chat" replace />} />
          </Routes>
        </Suspense>
      </WorkspaceShell>

      <ToastViewport toasts={assistant.toasts} />
    </>
  );
}
