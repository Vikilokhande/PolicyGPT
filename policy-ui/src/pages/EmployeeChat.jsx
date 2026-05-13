import { memo, useState, useCallback } from "react";
import TopBar from "../components/rag/TopBar";
import ChatWindow from "../components/rag/ChatWindow";
import DocumentViewer from "../components/rag/DocumentViewer";

function EmployeeChat({
  session,
  messages,
  busy,
  workflowState,
  onSend,
  searchValue,
  onOpenUpload,
  canUpload = false,
  quickActions = [],
  onInputFocus,
  onInputBlur,
  serviceMode = "company",
  onChangeServiceMode,
  role = "employee",
  searchScope,
  onChangeScope,
  activeDocument,
  documents,
  onSelectDocument,
}) {
  // Document viewer only opens when user clicks a source chip
  const [viewerDoc, setViewerDoc] = useState(null);

  const handleSelectDocument = useCallback((doc) => {
    if (doc) {
      setViewerDoc(doc);
    }
    // Also fire any parent handler
    onSelectDocument?.(doc?.documentId || doc?.document_id || "");
  }, [onSelectDocument]);

  const handleCloseViewer = useCallback(() => {
    setViewerDoc(null);
    onSelectDocument?.("");
  }, [onSelectDocument]);

  // Only show viewer when user explicitly clicked a source chip
  // Do NOT fallback to parent activeDocument — that keeps the panel always open

  return (
    <div
      style={{
        display: "flex",
        flexDirection: "column",
        height: "100%",
        width: "100%",
        background: "#0f1117",
        color: "#ececf1",
        overflow: "hidden",
      }}
    >
      {/* Minimal top bar — just the mode switcher, no duplicate branding */}
      <TopBar serviceMode={serviceMode} onChangeServiceMode={onChangeServiceMode} />

      {/* Chat + Document panel */}
      <div style={{ display: "flex", flex: 1, overflow: "hidden" }}>
        {/* Chat window — takes full width when no document is open */}
        <div style={{ flex: 1, overflow: "hidden", minWidth: 0 }}>
          <ChatWindow
            messages={messages}
            busy={busy}
            onSend={onSend}
            onSelectDocument={handleSelectDocument}
            onOpenUpload={onOpenUpload}
            canUpload={canUpload}
          />
        </div>

        {/* Document viewer — only shows when a source is clicked */}
        {viewerDoc && (
          <DocumentViewer
            activeDocument={viewerDoc}
            onClose={handleCloseViewer}
          />
        )}
      </div>
    </div>
  );
}

export default memo(EmployeeChat);
