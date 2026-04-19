import { Eye, FileText, Grid, LayoutList, RefreshCw, Trash2 } from "lucide-react";
import { useMemo, useState } from "react";
import StatusBadge from "../ui/StatusBadge";
import EmptyState from "../ui/EmptyState";

const FILTERS = ["All", "Embedded", "Processing", "Failed"];
const SORT_OPTIONS = [
  { value: "date-desc", label: "Newest first" },
  { value: "date-asc", label: "Oldest first" },
  { value: "name-asc", label: "Name A→Z" },
  { value: "name-desc", label: "Name Z→A" },
];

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

function DocumentCardGrid({ document, status, onView, onReprocess, onDelete }) {
  return (
    <div className="documentCard">
      <div className="documentCardHead">
        <div className="documentCardFileIcon">
          <FileText size={18} />
        </div>
        <div className="documentCardName">
          <strong title={document.name}>{document.name}</strong>
          <span>
            Last activity{" "}
            {new Date(document.lastReferencedAt || document.addedAt || Date.now()).toLocaleDateString()}
          </span>
        </div>
      </div>

      <div className="documentCardMeta">
        <StatusBadge status={status}>
          {status === "embedded" ? "Embedded" : status === "processing" ? "Processing" : "Failed"}
        </StatusBadge>
        <span>{document.chunkCount || Math.max(3, (document.references || 1) * 3)} chunks</span>
        <span>{document.references || 1} refs</span>
      </div>

      <div className="documentCardActions">
        <button type="button" className="softActionButton" onClick={() => onView(document)} title="View document">
          <Eye size={14} />
          View
        </button>
        <button type="button" className="softActionButton" onClick={() => onReprocess(document)} title="Reprocess document">
          <RefreshCw size={14} />
          Reprocess
        </button>
        <button
          type="button"
          className="softActionButton dangerAction"
          onClick={() => onDelete(document.id)}
          title="Delete document"
        >
          <Trash2 size={14} />
          Delete
        </button>
      </div>
    </div>
  );
}

function DocumentRowList({ document, status, onView, onReprocess, onDelete }) {
  return (
    <div className="documentListRow">
      <div className="documentCardFileIcon" style={{ width: 34, height: 34, borderRadius: 8, flexShrink: 0 }}>
        <FileText size={16} />
      </div>
      <div style={{ flex: 1, minWidth: 0 }}>
        <strong style={{ display: "block", fontSize: 14, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
          {document.name}
        </strong>
        <span style={{ fontSize: 12, color: "var(--text-muted)" }}>
          {document.chunkCount || 0} chunks · {document.references || 1} refs
        </span>
      </div>
      <StatusBadge status={status}>
        {status === "embedded" ? "Embedded" : status === "processing" ? "Processing" : "Failed"}
      </StatusBadge>
      <div className="documentListRowActions">
        <button type="button" className="iconButton iconButtonSmall" onClick={() => onView(document)} title="View">
          <Eye size={14} />
        </button>
        <button type="button" className="iconButton iconButtonSmall" onClick={() => onReprocess(document)} title="Reprocess">
          <RefreshCw size={14} />
        </button>
        <button
          type="button"
          className="iconButton iconButtonSmall dangerAction"
          onClick={() => onDelete(document.id)}
          title="Delete"
        >
          <Trash2 size={14} />
        </button>
      </div>
    </div>
  );
}

export default function DocumentLibrary({ documents, onView, onReprocess, onDelete }) {
  const [viewMode, setViewMode] = useState("grid");
  const [activeFilter, setActiveFilter] = useState("All");
  const [sort, setSort] = useState("date-desc");

  const filtered = useMemo(() => {
    let list = [...documents];

    if (activeFilter !== "All") {
      list = list.filter((doc) => {
        const status = getDocumentStatus(doc);
        return status === activeFilter.toLowerCase();
      });
    }

    list.sort((a, b) => {
      const nameA = (a.name || "").toLowerCase();
      const nameB = (b.name || "").toLowerCase();
      const dateA = new Date(a.lastReferencedAt || a.addedAt || 0).getTime();
      const dateB = new Date(b.lastReferencedAt || b.addedAt || 0).getTime();

      if (sort === "name-asc") return nameA.localeCompare(nameB);
      if (sort === "name-desc") return nameB.localeCompare(nameA);
      if (sort === "date-asc") return dateA - dateB;
      return dateB - dateA; // date-desc default
    });

    return list;
  }, [activeFilter, documents, sort]);

  return (
    <div>
      {/* Controls */}
      <div className="documentLibraryHeader">
        <div className="filterBar">
          {FILTERS.map((filter) => (
            <button
              key={filter}
              type="button"
              className={`filterChip ${activeFilter === filter ? "filterChipActive" : ""}`}
              onClick={() => setActiveFilter(filter)}
            >
              {filter}
            </button>
          ))}
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <select
            className="sortSelect"
            value={sort}
            onChange={(event) => setSort(event.target.value)}
            aria-label="Sort documents"
          >
            {SORT_OPTIONS.map((opt) => (
              <option key={opt.value} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>

          <div className="viewToggle" role="group" aria-label="View mode">
            <button
              type="button"
              className={`viewToggleBtn ${viewMode === "grid" ? "viewToggleBtnActive" : ""}`}
              onClick={() => setViewMode("grid")}
              title="Grid view"
            >
              <Grid size={14} />
            </button>
            <button
              type="button"
              className={`viewToggleBtn ${viewMode === "list" ? "viewToggleBtnActive" : ""}`}
              onClick={() => setViewMode("list")}
              title="List view"
            >
              <LayoutList size={14} />
            </button>
          </div>
        </div>
      </div>

      {/* Content */}
      {filtered.length === 0 ? (
        <EmptyState
          icon={FileText}
          title="No documents found"
          description={
            activeFilter !== "All"
              ? `No ${activeFilter.toLowerCase()} documents. Try a different filter.`
              : "Upload a document to get started."
          }
        />
      ) : viewMode === "grid" ? (
        <div className="documentGrid">
          {filtered.map((document) => (
            <DocumentCardGrid
              key={document.id}
              document={document}
              status={getDocumentStatus(document)}
              onView={onView}
              onReprocess={onReprocess}
              onDelete={onDelete}
            />
          ))}
        </div>
      ) : (
        <div className="documentListView">
          {filtered.map((document) => (
            <DocumentRowList
              key={document.id}
              document={document}
              status={getDocumentStatus(document)}
              onView={onView}
              onReprocess={onReprocess}
              onDelete={onDelete}
            />
          ))}
        </div>
      )}
    </div>
  );
}
