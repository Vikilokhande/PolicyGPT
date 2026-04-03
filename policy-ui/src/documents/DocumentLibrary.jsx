import { Eye, RefreshCw, Trash2 } from "lucide-react";
import GlassCard from "../cards/GlassCard";
import StatusBadge from "../ui/StatusBadge";

function getDocumentStatus(document) {
  if (document.status === "failed") {
    return "failed";
  }

  if (document.status === "embedded" || document.status === "completed" || document.chunkCount > 0) {
    return "embedded";
  }

  if (document.status) {
    return "processing";
  }

  if (document.references === 0) {
    return "processing";
  }

  return "embedded";
}

export default function DocumentLibrary({
  documents,
  onView,
  onReprocess,
  onDelete,
}) {
  return (
    <div className="documentGrid">
      {documents.map((document) => {
        const status = getDocumentStatus(document);

        return (
          <GlassCard
            key={document.id}
            className="documentCard"
            eyebrow={document.origin === "upload" ? "Uploaded" : "Referenced"}
            title={document.name}
            description={`Last activity ${new Date(
              document.lastReferencedAt || document.addedAt || Date.now()
            ).toLocaleDateString()}`}
          >
            <div className="documentCardMeta">
              <StatusBadge status={status}>
                {status === "embedded"
                  ? "Embedded"
                  : status === "processing"
                    ? "Processing"
                    : "Failed"}
              </StatusBadge>
              <span>{document.chunkCount || Math.max(3, (document.references || 1) * 3)} chunks</span>
              <span>{document.references || 1} references</span>
            </div>

            <div className="documentCardActions">
              <button type="button" className="softActionButton" onClick={() => onView(document)}>
                <Eye size={16} />
                View
              </button>
              <button type="button" className="softActionButton" onClick={() => onReprocess(document)}>
                <RefreshCw size={16} />
                Reprocess
              </button>
              <button type="button" className="softActionButton dangerAction" onClick={() => onDelete(document.id)}>
                <Trash2 size={16} />
                Delete
              </button>
            </div>
          </GlassCard>
        );
      })}
    </div>
  );
}
