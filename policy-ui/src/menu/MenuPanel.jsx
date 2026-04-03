import { useAuth } from "../context/AuthContext";
import Modal from "../ui/Modal";
import DocumentsMenu from "./DocumentsMenu";
import ManagementMenu from "./ManagementMenu";

function SettingsPanel() {
  return (
    <div className="menuSectionStack">
      <section className="menuSection">
        <h3>Settings</h3>
        <p>The current UI uses a compact conversation-first layout on top of the same backend flow.</p>
      </section>
      <section className="menuSection">
        <h3>Display</h3>
        <p>Compact dark theme enabled.</p>
      </section>
    </div>
  );
}

function ProfilePanel() {
  const { user } = useAuth();

  return (
    <div className="menuSectionStack">
      <section className="menuSection">
        <h3>User profile</h3>
        <div className="profileMiniGrid">
          <span>Name</span>
          <strong>{user?.name || "-"}</strong>
          <span>Username</span>
          <strong>{user?.username || "-"}</strong>
          <span>Role</span>
          <strong>{user?.role || "employee"}</strong>
          <span>Email</span>
          <strong>{user?.email || "-"}</strong>
        </div>
      </section>
    </div>
  );
}

const PANEL_META = {
  documents: {
    title: "Documents",
    subtitle: "Upload, summarize, and manage document visibility.",
  },
  management: {
    title: "Management",
    subtitle: "Role-aware shortcuts for management access.",
  },
  settings: {
    title: "Settings",
    subtitle: "UI and workspace details.",
  },
  profile: {
    title: "Profile",
    subtitle: "Current user details from the existing auth flow.",
  },
};

export default function MenuPanel({
  panel,
  open,
  onClose,
  documents,
  onUploadSuccess,
  onRemoveDocument,
  onToast,
}) {
  const meta = PANEL_META[panel] || PANEL_META.documents;

  return (
    <Modal open={open} title={meta.title} subtitle={meta.subtitle} onClose={onClose}>
      {panel === "documents" ? (
        <DocumentsMenu
          documents={documents}
          onUploadSuccess={onUploadSuccess}
          onRemoveDocument={onRemoveDocument}
          onToast={onToast}
        />
      ) : null}
      {panel === "management" ? <ManagementMenu /> : null}
      {panel === "settings" ? <SettingsPanel /> : null}
      {panel === "profile" ? <ProfilePanel /> : null}
    </Modal>
  );
}
