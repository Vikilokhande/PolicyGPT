import { Suspense, lazy, useState } from "react";
import { Navigate, Route, Routes } from "react-router-dom";
import { useAuth } from "../context/AuthContext";
import WorkspaceShell from "../layout/WorkspaceShell";
import ToastViewport from "../layout/ToastViewport";
import { buildAnalyticsSnapshot } from "../services/analyticsService";
import {
  addUploadedDocument,
  createInitialChatState,
  loadChatState,
  saveChatState,
} from "../services/chatService";
import { updateHrRequestStatus } from "../services/hrService";

const HRDashboard = lazy(() => import("./HRDashboard"));
const PolicyManagement = lazy(() => import("./PolicyManagement"));
const UserAnalytics = lazy(() => import("./UserAnalytics"));
const QueriesPage = lazy(() => import("./QueriesPage"));
const AdminRequestsPage = lazy(() => import("./AdminRequestsPage"));
const AdminSettingsPage = lazy(() => import("./AdminSettingsPage"));

const navItems = [
  { label: "Analytics Dashboard", to: "/management/dashboard", icon: "BarChart3" },
  { label: "Policies", to: "/management/policies", icon: "FileText" },
  { label: "Users", to: "/management/users", icon: "Users" },
  { label: "Queries", to: "/management/queries", icon: "MessageSquare" },
  { label: "HR Requests", to: "/management/requests", icon: "Briefcase" },
  { label: "Settings", to: "/management/settings", icon: "Settings" },
];

export default function ManagementDashboard() {
  const { user, token } = useAuth();
  const [searchValue, setSearchValue] = useState("");
  const [toasts, setToasts] = useState([]);
  const snapshot = buildAnalyticsSnapshot();

  function pushToast(message, tone = "success") {
    const id = `${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
    setToasts((current) => [...current, { id, message, tone }]);
    window.setTimeout(
      () => setToasts((current) => current.filter((toast) => toast.id !== id)),
      3600
    );
  }

  function handlePolicyUpload(document) {
    if (!user) {
      return;
    }

    const state = loadChatState(user) || createInitialChatState();
    saveChatState(
      user,
      addUploadedDocument(state, { ...document, origin: "policy", temporary: false })
    );
    pushToast(`${document.name} has been added to the policy workspace.`);
  }

  async function handleRequestStatusChange(requestId, status) {
    try {
      await updateHrRequestStatus(requestId, status, token);
      pushToast(`Request moved to ${status.replace("_", " ")}.`);
    } catch {
      pushToast("Failed to update request status.", "error");
    }
  }

  return (
    <>
      <WorkspaceShell
        appName="DockTalk Admin"
        workspaceName="Admin Workspace"
        navItems={navItems}
        headerTitle="Admin Workspace"
        searchValue={searchValue}
        onSearchChange={setSearchValue}
        searchPlaceholder="Search analytics, policies, users, or requests"
        statusLabel="Live analytics"
        user={user}
      >
        <Suspense fallback={<div className="panelLoader">Loading dashboard...</div>}>
          <Routes>
            <Route index element={<Navigate to="dashboard" replace />} />
            <Route path="dashboard" element={<HRDashboard snapshot={snapshot} />} />
            <Route
              path="policies"
              element={
                <PolicyManagement
                  policies={snapshot.documents.filter((document) => document.origin === "policy")}
                  onUploadComplete={handlePolicyUpload}
                  searchValue={searchValue}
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
            <Route path="settings" element={<AdminSettingsPage snapshot={snapshot} />} />
            <Route path="*" element={<Navigate to="dashboard" replace />} />
          </Routes>
        </Suspense>
      </WorkspaceShell>

      <ToastViewport toasts={toasts} />
    </>
  );
}
