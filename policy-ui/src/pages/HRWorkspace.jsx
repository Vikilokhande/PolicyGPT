import { Suspense, lazy, useEffect, useState } from "react";
import { Navigate, Route, Routes, useNavigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext";
import WorkspaceShell from "../layout/WorkspaceShell";
import ToastViewport from "../layout/ToastViewport";
import Modal from "../ui/Modal";
import useAssistantWorkspace from "../hooks/useAssistantWorkspace";
import { buildAnalyticsSnapshot } from "../services/analyticsService";
import { updateHrRequestStatus } from "../services/hrService";

const EmployeeChat = lazy(() => import("./EmployeeChat"));
const EmployeeUpload = lazy(() => import("./EmployeeUpload"));
const HRDashboard = lazy(() => import("./HRDashboard"));
const AdminRequestsPage = lazy(() => import("./AdminRequestsPage"));
const ProfilePage = lazy(() => import("./ProfilePage"));

export default function HRWorkspace() {
  const { user, token } = useAuth();
  const navigate = useNavigate();
  const assistant = useAssistantWorkspace({
    user,
    token,
    role: "hr",
    serverDocumentVisibility: "history-only",
  });
  const { startNewChat } = assistant;
  const [analyticsRevision, setAnalyticsRevision] = useState(0);
  const [snapshot, setSnapshot] = useState(() => buildAnalyticsSnapshot());
  const [uploadModalOpen, setUploadModalOpen] = useState(false);
  const [pendingChatUploadFile, setPendingChatUploadFile] = useState(null);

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

    const bootKey = `docktalk-chat-boot:hr:${user.id}`;

    if (sessionStorage.getItem(bootKey) === token) {
      return;
    }

    sessionStorage.setItem(bootKey, token);
    startNewChat();
    navigate("/hr/chat", { replace: true });
  }, [navigate, startNewChat, token, user?.id]);

  async function handleRequestStatusChange(requestId, status) {
    try {
      await updateHrRequestStatus(requestId, status, token);
      assistant.pushToast(`Request moved to ${status.replace("_", " ")}.`);
      setAnalyticsRevision((current) => current + 1);
    } catch {
      assistant.pushToast("Failed to update request status.", "error");
    }
  }

  function handleUploadComplete(document) {
    assistant.handleUploadComplete(document, {
      scope: "my-document",
      message: `${document.name} uploaded as a temporary document. Embedding will continue in the background.`,
    });
    setPendingChatUploadFile(null);
    setUploadModalOpen(false);
    navigate("/hr/chat");
  }

  const sidebarSections = [
    {
      title: "Assistant",
      items: [
        { label: "Chat", to: "/hr/chat", icon: "MessageSquare" },
        {
          label: "Upload Document",
          icon: "Upload",
          onClick: () => setUploadModalOpen(true),
        },
      ],
    },
    {
      title: "Insights",
      items: [{ label: "Analytics", to: "/hr/analytics", icon: "BarChart3" }],
    },
    {
      title: "Requests",
      items: [{ label: "Requests", to: "/hr/requests", icon: "Briefcase" }],
    },
  ];

  const accountItems = [
    { label: "Voice Assistant", to: "/voice", icon: "AudioLines", className: "sidebarLinkVoice" },
    { label: "Profile", to: "/hr/profile", icon: "UserRound" },
  ];

  return (
    <>
      <WorkspaceShell
        appName="DockTalk HR"
        workspaceName="HR Workspace"
        sidebarSections={sidebarSections}
        accountItems={accountItems}
        headerTitle="Assistant Workspace"
        searchValue={assistant.searchValue}
        onSearchChange={assistant.setSearchValue}
        searchPlaceholder="Search analytics or chat"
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
            navigate("/hr/chat");
          },
          onRenameSession: assistant.renameSession,
          onDeleteSession: assistant.deleteSession,
          onNewChat: () => {
            assistant.startNewChat();
            navigate("/hr/chat");
          },
        }}
        profileMenuItems={[
          { label: "Profile", onClick: () => navigate("/hr/profile") },
          { label: "Chat history", onClick: () => navigate("/hr/chat") },
          { label: "Analytics", onClick: () => navigate("/hr/analytics") },
        ]}
      >
        <Suspense fallback={<div className="panelLoader">Loading workspace...</div>}>
          <Routes>
            <Route index element={<Navigate to="chat" replace />} />
            <Route path="dashboard" element={<Navigate to="../chat" replace />} />
            <Route path="analytics" element={<HRDashboard snapshot={snapshot} />} />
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
                  role="hr"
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
                  onOpenUpload={(file) => {
                    setPendingChatUploadFile(file || null);
                    setUploadModalOpen(true);
                  }}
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
            <Route path="assistant" element={<Navigate to="../chat" replace />} />
            <Route path="policies" element={<Navigate to="../chat" replace />} />
            <Route path="queries" element={<Navigate to="../analytics" replace />} />
            <Route path="settings" element={<Navigate to="../chat" replace />} />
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

      <Modal
        open={uploadModalOpen}
        title="Upload Temporary Document"
        subtitle="HR uploads remain temporary and use the existing upload workflow."
        onClose={() => {
          setPendingChatUploadFile(null);
          setUploadModalOpen(false);
        }}
      >
        <Suspense fallback={<div className="panelLoader">Loading upload...</div>}>
          <EmployeeUpload
            role="hr"
            title="Upload Temporary PDF"
            description="Add a temporary PDF to the HR workspace without exposing admin controls."
            initialFile={pendingChatUploadFile}
            autoUpload={Boolean(pendingChatUploadFile)}
            onUploadComplete={handleUploadComplete}
          />
        </Suspense>
      </Modal>

      <ToastViewport toasts={assistant.toasts} />
    </>
  );
}
