import { Suspense, lazy, useEffect, useMemo, useState } from "react";
import { Navigate, Route, Routes, useNavigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext";
import WorkspaceShell from "../layout/WorkspaceShell";
import ToastViewport from "../layout/ToastViewport";
import useAssistantWorkspace from "../hooks/useAssistantWorkspace";
import { createHrRequest, getRequestsForUser } from "../services/hrService";

const EmployeeChat = lazy(() => import("./EmployeeChat"));
const EmployeeUpload = lazy(() => import("./EmployeeUpload"));
const EmployeeRequestsPage = lazy(() => import("./EmployeeRequestsPage"));
const HRContactPage = lazy(() => import("./HRContactPage"));
const ProfilePage = lazy(() => import("./ProfilePage"));

const navItems = [
  { label: "Chat", to: "/employee/chat", icon: "MessageSquare" },
  { label: "Upload Document", to: "/employee/upload", icon: "Upload" },
  { label: "My Requests", to: "/employee/requests", icon: "FileText" },
  { label: "HR Contact", to: "/employee/hr-contact", icon: "Users" },
  { label: "Profile", to: "/employee/profile", icon: "Settings" },
];

export default function EmployeeDashboard() {
  const { user, token } = useAuth();
  const navigate = useNavigate();
  const [requests, setRequests] = useState([]);
  const uploadOnlyFilter = useMemo(() => (document) => document.origin === "upload", []);
  const assistant = useAssistantWorkspace({
    user,
    token,
    role: "employee",
    documentFilter: uploadOnlyFilter,
  });

  useEffect(() => {
    if (!user) {
      return;
    }

    setRequests(getRequestsForUser(user));
  }, [user]);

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
    navigate("/employee/chat");
  }

  function handleCreateRequest(payload) {
    createHrRequest({
      ...payload,
      user,
    });

    setRequests(getRequestsForUser(user));
    assistant.pushToast("Your HR request has been submitted.");
    navigate("/employee/requests");
  }

  return (
    <>
      <WorkspaceShell
        appName="DockTalk Assistant"
        workspaceName="Employee Workspace"
        navItems={navItems}
        headerTitle="Employee Workspace"
        searchValue={assistant.searchValue}
        onSearchChange={assistant.setSearchValue}
        searchPlaceholder="Search queries, documents, or requests"
        statusLabel={assistant.busy ? "Processing" : "Assistant ready"}
        user={user}
        history={{
          sessions: assistant.sessions,
          activeSessionId: assistant.activeSession?.id,
          searchTerm: assistant.historySearch,
          onSearchChange: assistant.setHistorySearch,
          onSelectSession: assistant.selectSession,
          onRenameSession: assistant.renameSession,
          onDeleteSession: assistant.deleteSession,
          onNewChat: assistant.startNewChat,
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
                  onSend={assistant.sendMessage}
                  searchScope={assistant.searchScope}
                  onChangeScope={assistant.setSearchScope}
                  activeDocument={assistant.activeDocument}
                  documents={assistant.filteredDocuments}
                  onSelectDocument={assistant.selectDocument}
                  searchValue={assistant.searchValue}
                  onOpenUpload={() => navigate("/employee/upload")}
                  canUpload
                />
              }
            />
            <Route
              path="upload"
              element={<EmployeeUpload onUploadComplete={handleUploadComplete} />}
            />
            <Route
              path="requests"
              element={<EmployeeRequestsPage requests={filteredRequests} />}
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

      <ToastViewport toasts={assistant.toasts} />
    </>
  );
}
