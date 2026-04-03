import { Suspense, lazy, useEffect, useState } from "react";
import { Navigate, Route, Routes, useNavigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext";
import WorkspaceShell from "../layout/WorkspaceShell";
import ToastViewport from "../layout/ToastViewport";
import useAssistantWorkspace from "../hooks/useAssistantWorkspace";
import { buildAnalyticsSnapshot } from "../services/analyticsService";
import { updateHrRequest } from "../services/hrService";

const EmployeeChat = lazy(() => import("./EmployeeChat"));
const HRDashboard = lazy(() => import("./HRDashboard"));
const PolicyManagement = lazy(() => import("./PolicyManagement"));
const UserAnalytics = lazy(() => import("./UserAnalytics"));
const QueriesPage = lazy(() => import("./QueriesPage"));
const AdminRequestsPage = lazy(() => import("./AdminRequestsPage"));
const AdminSettingsPage = lazy(() => import("./AdminSettingsPage"));
const ProfilePage = lazy(() => import("./ProfilePage"));

const navItems = [
  { label: "Analytics", to: "/admin/analytics", icon: "BarChart3" },
  { label: "Policies", to: "/admin/policies", icon: "FileText" },
  { label: "Users", to: "/admin/users", icon: "Users" },
  { label: "Queries", to: "/admin/queries", icon: "MessageSquare" },
  { label: "HR Requests", to: "/admin/requests", icon: "Briefcase" },
  { label: "Assistant", to: "/admin/assistant", icon: "MessageSquare" },
  { label: "Settings", to: "/admin/settings", icon: "Settings" },
];

export default function AdminDashboard() {
  const { user, token } = useAuth();
  const navigate = useNavigate();
  const assistant = useAssistantWorkspace({
    user,
    token,
    role: "admin",
  });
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

  function handlePolicyUpload(document) {
    assistant.handleUploadComplete(document, {
      scope: "company",
      message: `${document.name} uploaded successfully. Embedding will continue in the background.`,
    });
    setAnalyticsRevision((current) => current + 1);
  }

  function handleRequestStatusChange(requestId, status) {
    updateHrRequest(requestId, { status });
    assistant.pushToast(`Request moved to ${status.replace("_", " ")}.`);
    setAnalyticsRevision((current) => current + 1);
  }

  return (
    <>
      <WorkspaceShell
        appName="DockTalk Admin"
        workspaceName="Admin Workspace"
        navItems={navItems}
        headerTitle="Admin Workspace"
        searchValue={assistant.searchValue}
        onSearchChange={assistant.setSearchValue}
        searchPlaceholder="Search analytics, policies, queries, or chat"
        statusLabel={assistant.busy ? "Processing" : "Assistant ready"}
        user={user}
        history={{
          sessions: assistant.sessions,
          activeSessionId: assistant.activeSession?.id,
          searchTerm: assistant.historySearch,
          onSearchChange: assistant.setHistorySearch,
          onSelectSession: (sessionId) => {
            assistant.selectSession(sessionId);
            navigate("/admin/assistant");
          },
          onRenameSession: assistant.renameSession,
          onDeleteSession: assistant.deleteSession,
          onNewChat: () => {
            assistant.startNewChat();
            navigate("/admin/assistant");
          },
        }}
        profileMenuItems={[
          { label: "Profile", onClick: () => navigate("/admin/profile") },
          { label: "Chat history", onClick: () => navigate("/admin/assistant") },
          { label: "Settings", onClick: () => navigate("/admin/settings") },
        ]}
      >
        <Suspense fallback={<div className="panelLoader">Loading page...</div>}>
          <Routes>
            <Route index element={<Navigate to="analytics" replace />} />
            <Route path="analytics" element={<HRDashboard snapshot={snapshot} />} />
            <Route
              path="policies"
              element={
                <PolicyManagement
                  policies={assistant.documents.filter((document) => document.origin === "policy")}
                  onUploadComplete={handlePolicyUpload}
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
                  requests={snapshot.requests}
                  onUpdateStatus={handleRequestStatusChange}
                />
              }
            />
            <Route
              path="assistant"
              element={
                <EmployeeChat
                  role="admin"
                  session={assistant.activeSession}
                  messages={assistant.filteredMessages}
                  busy={assistant.busy}
                  onSend={assistant.sendMessage}
                  searchScope={assistant.searchScope}
                  onChangeScope={assistant.setSearchScope}
                  activeDocument={assistant.activeDocument}
                  documents={assistant.filteredDocuments}
                  onSelectDocument={assistant.selectDocument}
                  searchValue={assistant.searchValue}
                  onOpenUpload={() => navigate("/admin/policies")}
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
            <Route path="*" element={<Navigate to="analytics" replace />} />
          </Routes>
        </Suspense>
      </WorkspaceShell>

      <ToastViewport toasts={assistant.toasts} />
    </>
  );
}
