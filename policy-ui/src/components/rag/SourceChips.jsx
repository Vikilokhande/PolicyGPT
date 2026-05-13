import { FileText } from "lucide-react";

function normalizeSource(source, index) {
  if (typeof source === "string") {
    return {
      name: source.split(/[\\/]/).pop() || "Document",
      page: 1,
      document_id: "",
      url: "",
      text: "",
      _key: `${source}:1`,
    };
  }

  const name =
    source.document_name ||
    source.title ||
    source.name ||
    (source.source || "").split(/[\\/]/).pop() ||
    "Document";
  const page = source.page || source.page_number || 1;
  const documentId =
    source.document_id ||
    source.documentId ||
    source.backendDocumentId ||
    source.id ||
    "";
  // Accept both snake_case and camelCase variants from different code paths
  const url =
    source.url ||
    source.file_url ||
    source.fileUrl ||
    source.source_link ||
    source.sourceLink ||
    source.highlighted_pdf_path ||
    source.highlightedPdfPath ||
    "";
  // Preserve answer/chunk text for PDF highlighting
  const text =
    source.text ||
    source.chunk_text ||
    source.chunkText ||
    source.answer ||
    source.answerText ||
    "";

  return {
    ...source,
    name,
    page,
    document_id: documentId,
    documentId,
    url,
    text,
    _key: `${name}:${page}`,
  };
}

function deduplicateSources(sources) {
  const seen = new Set();
  const unique = [];

  for (const source of sources) {
    if (!seen.has(source._key)) {
      seen.add(source._key);
      unique.push(source);
    }
  }

  return unique;
}

export default function SourceChips({ sources, onSelectDocument }) {
  if (!sources || sources.length === 0) return null;

  const normalized = sources.map(normalizeSource);
  const unique = deduplicateSources(normalized);

  return (
    <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginTop: 10 }}>
      {unique.map((source, index) => (
        <button
          key={source._key || index}
          onClick={() => onSelectDocument?.({
            name: source.name,
            title: source.name,
            page: source.page,
            document_id: source.document_id,
            documentId: source.document_id,
            backendDocumentId: source.document_id,
            url: source.url,
            file_url: source.file_url || source.fileUrl || "",
            fileUrl: source.fileUrl || source.file_url || "",
            source_link: source.source_link || source.url,
            sourceLink: source.source_link || source.sourceLink || source.url,
            highlighted_pdf_path: source.highlighted_pdf_path || "",
            highlightedPdfPath: source.highlighted_pdf_path || source.highlightedPdfPath || "",
            origin: source.origin || "reference",
            text: source.text || "",
            answerText: source.text || "",
          })}
          style={{
            display: "inline-flex",
            alignItems: "center",
            gap: 5,
            fontSize: 12,
            fontWeight: 500,
            color: "#8e8ea0",
            padding: "4px 10px",
            borderRadius: 8,
            background: "rgba(255,255,255,0.04)",
            border: "1px solid rgba(255,255,255,0.08)",
            cursor: "pointer",
            transition: "all 0.12s ease",
          }}
          onMouseEnter={(e) => {
            e.currentTarget.style.background = "rgba(255,255,255,0.08)";
            e.currentTarget.style.borderColor = "rgba(255,255,255,0.14)";
            e.currentTarget.style.color = "#ececf1";
          }}
          onMouseLeave={(e) => {
            e.currentTarget.style.background = "rgba(255,255,255,0.04)";
            e.currentTarget.style.borderColor = "rgba(255,255,255,0.08)";
            e.currentTarget.style.color = "#8e8ea0";
          }}
        >
          <FileText size={12} />
          {source.name} · p.{source.page}
        </button>
      ))}
    </div>
  );
}
