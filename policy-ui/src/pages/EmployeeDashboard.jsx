import { Suspense, lazy, useEffect, useMemo, useState } from "react";
import { Navigate, Route, Routes, useNavigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext";
import WorkspaceShell from "../layout/WorkspaceShell";
import ToastViewport from "../layout/ToastViewport";
import Modal from "../ui/Modal";
import useAssistantWorkspace from "../hooks/useAssistantWorkspace";
import { createHrRequest, fetchAllRequests } from "../services/hrService";

const EmployeeChat = lazy(() => import("./EmployeeChat"));
const EmployeeUpload = lazy(() => import("./EmployeeUpload"));
const EmployeeRequestsPage = lazy(() => import("./EmployeeRequestsPage"));
const HRContactPage = lazy(() => import("./HRContactPage"));
const ProfilePage = lazy(() => import("./ProfilePage"));

export default function EmployeeDashboard() {
  const { user, token } = useAuth();
  const navigate = useNavigate();
  const [requests, setRequests] = useState([]);
  const [uploadModalOpen, setUploadModalOpen] = useState(false);
  const [pendingChatUploadFile, setPendingChatUploadFile] = useState(null);
  const uploadOnlyFilter = useMemo(() => (document) => document.origin === "upload", []);
  const assistant = useAssistantWorkspace({
    user,
    token,
    role: "employee",
    documentFilter: uploadOnlyFilter,
  });
  const { startNewChat } = assistant;

  useEffect(() => {
    if (!user || !token) {
      return;
    }

    fetchAllRequests(token)
      .then((data) => setRequests(data))
      .catch((err) => {
        console.error("[EmployeeDashboard] HR requests load failed:", err?.message);
        setRequests([]);
        if (err?.isAuthError) return;
        assistant.pushToast?.("Could not load HR requests. Please try again.", "error");
      });
  }, [user, token]);

  useEffect(() => {
    if (!user?.id || !token) {
      return;
    }

    const bootKey = `docktalk-chat-boot:employee:${user.id}`;

    if (sessionStorage.getItem(bootKey) === token) {
      return;
    }

    sessionStorage.setItem(bootKey, token);
    startNewChat();
    navigate("/employee/chat", { replace: true });
  }, [navigate, startNewChat, token, user?.id]);

  const filteredRequests = useMemo(() => {
    if (!assistant.searchValue.trim()) {
      return requests;
    }

    const query = assistant.searchValue.toLowerCase();
    return requests.filter(
      (request) =>
        request.subject.toLowerCase().includes(query) ||
        request.description.toLowerCase().includes(query)
    );
  }, [assistant.searchValue, requests]);

  function handleUploadComplete(document) {
    assistant.handleUploadComplete(document, {
      scope: "my-document",
    });
    setPendingChatUploadFile(null);
    setUploadModalOpen(false);
    navigate("/employee/chat");
  }

  async function handleCreateRequest(payload) {
    try {
      await createHrRequest(payload, token);
      const data = await fetchAllRequests(token);
      setRequests(data);
      assistant.pushToast("Your HR request has been submitted.");
      navigate("/employee/requests");
    } catch {
      assistant.pushToast("Failed to submit request.", "error");
    }
  }

  const sidebarSections = [
    {
      title: "Tools",
      items: [
        {
          label: "Upload Document",
          icon: "Upload",
          onClick: () => setUploadModalOpen(true),
        },
        { label: "HR Requests", to: "/employee/requests", icon: "Briefcase" },
      ],
    },
  ];

  const accountItems = [
    { label: "Voice Assistant", to: "/voice", icon: "AudioLines", className: "sidebarLinkVoice" },
    { label: "Profile", to: "/employee/profile", icon: "UserRound" },
  ];

  return (
    <>
      <WorkspaceShell
        appName="DockTalk Assistant"
        workspaceName="Employee Workspace"
        sidebarSections={sidebarSections}
        accountItems={accountItems}
        headerTitle="Assistant Workspace"
        searchValue={assistant.searchValue}
        onSearchChange={assistant.setSearchValue}
        searchPlaceholder="Search conversations or requests"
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
            navigate("/employee/chat");
          },
          onRenameSession: assistant.renameSession,
          onDeleteSession: assistant.deleteSession,
          onNewChat: () => {
            assistant.startNewChat();
            navigate("/employee/chat");
          },
        }}
        profileMenuItems={[
          { label: "Profile", onClick: () => navigate("/employee/profile") },
          { label: "Chat history", onClick: () => navigate("/employee/chat") },
          { label: "Settings", onClick: () => navigate("/employee/profile") },
        ]}
      >
        <Suspense fallback={<div className="panelLoader">Loading page...</div>}>
          <Routes>
            <Route index element={<Navigate to="chat" replace />} />
            <Route
              path="chat"
              element={
                <EmployeeChat
                  role="employee"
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
                />
              }
            />
            <Route path="upload" element={<Navigate to="../chat" replace />} />
            <Route
              path="requests"
              element={<EmployeeRequestsPage token={token} />}
            />
            <Route
              path="hr-contact"
              element={<HRContactPage requests={requests} onSubmitRequest={handleCreateRequest} />}
            />
            <Route
              path="profile"
              element={
                <ProfilePage
                  user={user}
                  documents={assistant.documents}
                  requests={requests}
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
        title="Upload Document"
        subtitle="Add a temporary PDF and continue chatting in the same workspace."
        onClose={() => {
          setPendingChatUploadFile(null);
          setUploadModalOpen(false);
        }}
      >
        <Suspense fallback={<div className="panelLoader">Loading upload...</div>}>
          <EmployeeUpload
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
