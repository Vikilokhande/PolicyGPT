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
const QueriesPage = lazy(() => import("./QueriesPage"));
const AdminRequestsPage = lazy(() => import("./AdminRequestsPage"));
const AdminSettingsPage = lazy(() => import("./AdminSettingsPage"));
const ProfilePage = lazy(() => import("./ProfilePage"));

const navItems = [
  { label: "Analytics", to: "/hr/dashboard", icon: "BarChart3" },
  { label: "Policies", to: "/hr/policies", icon: "FileText" },
  { label: "Queries", to: "/hr/queries", icon: "MessageSquare" },
  { label: "HR Requests", to: "/hr/requests", icon: "Briefcase" },
  { label: "Assistant", to: "/hr/assistant", icon: "MessageSquare" },
  { label: "Settings", to: "/hr/settings", icon: "Settings" },
];

export default function HRWorkspace() {
  const { user, token } = useAuth();
  const navigate = useNavigate();
  const assistant = useAssistantWorkspace({
    user,
    token,
    role: "hr",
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
        appName="DockTalk HR"
        workspaceName="HR Workspace"
        navItems={navItems}
        headerTitle="HR Workspace"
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
            navigate("/hr/assistant");
          },
          onRenameSession: assistant.renameSession,
          onDeleteSession: assistant.deleteSession,
          onNewChat: () => {
            assistant.startNewChat();
            navigate("/hr/assistant");
          },
        }}
        profileMenuItems={[
          { label: "Profile", onClick: () => navigate("/hr/profile") },
          { label: "Chat history", onClick: () => navigate("/hr/assistant") },
          { label: "Settings", onClick: () => navigate("/hr/settings") },
        ]}
      >
        <Suspense fallback={<div className="panelLoader">Loading workspace...</div>}>
          <Routes>
            <Route index element={<Navigate to="dashboard" replace />} />
            <Route path="dashboard" element={<HRDashboard snapshot={snapshot} />} />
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
                  role="hr"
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
                  onOpenUpload={() => navigate("/hr/policies")}
                  canUpload
                  quickActions={[
                    {
                      label: "Leave trends",
                      prompt: "Summarize the current leave guidance and the most relevant policy sources.",
                    },
                    {
                      label: "HR policy checks",
                      prompt: "Which indexed policy documents cover reimbursement, leave, and approvals?",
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
            <Route path="*" element={<Navigate to="dashboard" replace />} />
          </Routes>
        </Suspense>
      </WorkspaceShell>

      <ToastViewport toasts={assistant.toasts} />
    </>
  );
}
