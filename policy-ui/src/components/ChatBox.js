import { useEffect, useRef, useState } from "react";
import { useAuth } from "../context/AuthContext";
import { askPolicyQuestion, getPolicySources } from "../services/policyService";
import PdfPreview from "./PdfPreview";

export default function ChatBox({ history, onHistoryChange, selectedQuestion }) {
  const { user } = useAuth();
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [history, loading]);

  useEffect(() => {
    if (selectedQuestion) {
      setQuestion(selectedQuestion);
    }
  }, [selectedQuestion]);

  const handleAsk = async () => {
    const trimmedQuestion = question.trim();

    if (!trimmedQuestion || loading) {
      return;
    }

    setError("");
    setLoading(true);
    setQuestion("");

    const nextEntry = {
      id: Date.now(),
      question: trimmedQuestion,
      answer: "",
      sources: [],
      askedAt: new Date().toISOString(),
      documentName: "",
      pageNumber: null,
      highlightedPdfPath: "",
      highlightBoxes: [],
    };

    onHistoryChange((previous) => [...previous, nextEntry]);

    try {
      await askPolicyQuestion(
        trimmedQuestion,
        user.token,
        (partialAnswer) => {
          onHistoryChange((previous) =>
            previous.map((entry) =>
              entry.id === nextEntry.id
                ? {
                    ...entry,
                    answer: partialAnswer,
                  }
                : entry
            )
          );
        },
        (metadata) => {
          onHistoryChange((previous) =>
            previous.map((entry) =>
              entry.id === nextEntry.id
                ? {
                    ...entry,
                    sources: metadata.sources,
                    documentName: metadata.documentName,
                    pageNumber: metadata.pageNumber,
                    highlightedPdfPath: metadata.highlightedPdfPath,
                    highlightBoxes: metadata.highlightBoxes,
                  }
                : entry
            )
          );
        }
      );

      try {
        const metadata = await getPolicySources(trimmedQuestion);

        onHistoryChange((previous) =>
          previous.map((entry) =>
            entry.id === nextEntry.id
              ? {
                  ...entry,
                  sources: metadata.sources?.length ? metadata.sources : entry.sources,
                  documentName: metadata.documentName || entry.documentName,
                  pageNumber: metadata.pageNumber || entry.pageNumber,
                  highlightedPdfPath:
                    metadata.highlightedPdfPath || entry.highlightedPdfPath,
                  highlightBoxes:
                    metadata.highlightBoxes?.length
                      ? metadata.highlightBoxes
                      : entry.highlightBoxes,
                }
              : entry
          )
        );
      } catch {
        // Keep the answer visible even if preview metadata fails later.
      }
    } catch (requestError) {
      const message =
        requestError.message || "Unable to reach the backend right now.";

      setError(message);
      onHistoryChange((previous) =>
        previous.map((entry) =>
          entry.id === nextEntry.id
            ? {
                ...entry,
                answer: message,
              }
            : entry
        )
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <section className="chatPanel">
      <div className="panelHeader">
        <div>
          <h2>Policy Assistant</h2>
          <p>Ask questions against the indexed company policies.</p>
        </div>
      </div>

      <div className="messages">
        {history.length === 0 ? (
          <div className="emptyState">
            <h3>How can I help with your documents?</h3>
            <p>
              Ask about company policies, uploaded PDFs, or get quick summaries.
            </p>
          </div>
        ) : null}

        {history.map((entry) => (
          <article key={entry.id} className="conversationCard">
            <div className="userMessage">
              <div className="bubble bubbleUser">
                <p>{entry.question}</p>
              </div>
            </div>

            <div className="aiMessage">
              <div className="bubble bubbleAssistant">
                <p>{entry.answer || "Thinking..."}</p>
                {entry.sources?.length ? (
                  <div className="sourceList">
                    {entry.sources.map((source) => (
                      <span key={`${entry.id}-${source}`} className="sourceTag">
                        {source.split(/[\\/]/).pop()}
                      </span>
                    ))}
                  </div>
                ) : null}
                {entry.documentName ? (
                  <div className="answerMeta">
                    <span className="sourceTag">{entry.documentName}</span>
                    {entry.pageNumber ? (
                      <span className="sourceTag">Page {entry.pageNumber}</span>
                    ) : null}
                  </div>
                ) : null}
                <PdfPreview
                  highlightedPdfPath={entry.highlightedPdfPath}
                  pageNumber={entry.pageNumber}
                  highlightBoxes={entry.highlightBoxes}
                />
              </div>
            </div>
          </article>
        ))}

        {loading ? (
          <div className="aiMessage">
            <div className="bubble typing">
              <span />
              <span />
              <span />
            </div>
          </div>
        ) : null}

        <div ref={bottomRef} />
      </div>

      <div className="inputArea">
        <input
          value={question}
          placeholder="Ask a policy question..."
          onChange={(event) => setQuestion(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter") {
              handleAsk();
            }
          }}
          disabled={loading}
        />
        <button type="button" onClick={handleAsk} disabled={loading}>
          {loading ? "Sending..." : "Send"}
        </button>
      </div>

      {error ? <p className="panelError">{error}</p> : null}
    </section>
  );
}
