export default function QueryHistory({ history, onSelectQuestion }) {
  return (
    <section className="sidePanel">
      <div className="panelHeader">
        <div>
          <h2>Recent Questions</h2>
          <p>Reuse a previous question or track what was already asked.</p>
        </div>
      </div>

      <div className="historyList">
        {history.length === 0 ? (
          <p className="mutedText">Your question history will appear here.</p>
        ) : (
          history
            .slice()
            .reverse()
            .map((entry) => (
              <button
                key={entry.id}
                type="button"
                className="historyCard"
                onClick={() => onSelectQuestion(entry.question)}
              >
                <strong>{entry.question}</strong>
                <span>{new Date(entry.askedAt).toLocaleString()}</span>
              </button>
            ))
        )}
      </div>
    </section>
  );
}
