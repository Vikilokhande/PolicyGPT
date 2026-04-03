function formatDate(value) {
  if (!value) {
    return "Recently";
  }

  return new Date(value).toLocaleString([], {
    month: "short",
    day: "numeric",
    hour: "numeric",
    minute: "2-digit",
  });
}

export default function DocumentPanel({ documents, onRemoveDocument }) {
  return (
    <section className="toolCard documentCard">
      <div className="toolCardHeader">
        <div>
          <h2>Document list</h2>
          <p>Recent uploads and referenced policy sources from active chats.</p>
        </div>
      </div>

      {!documents.length ? (
        <div className="toolEmptyState">
          <strong>No documents yet</strong>
          <p>Upload a policy or ask a question to populate this panel.</p>
        </div>
      ) : (
        <div className="documentList">
          {documents.map((document) => (
            <article key={document.id} className="documentListItem">
              <div className="documentListHeader">
                <strong>{document.name}</strong>
                <button
                  type="button"
                  className="iconButton dangerText"
                  onClick={() => onRemoveDocument(document.id)}
                >
                  Remove
                </button>
              </div>

              <div className="documentMeta">
                <span className="detailChip">
                  {document.origin === "upload" ? "Uploaded" : "Referenced"}
                </span>
                {document.pageNumber ? (
                  <span className="detailChip">Last page {document.pageNumber}</span>
                ) : null}
                {document.references ? (
                  <span className="detailChip">{document.references} mentions</span>
                ) : null}
              </div>

              <p className="documentTimestamp">
                Last activity {formatDate(document.lastReferencedAt || document.addedAt)}
              </p>
            </article>
          ))}
        </div>
      )}
    </section>
  );
}
