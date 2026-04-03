import ChartCard from "../analytics/ChartCard";

export default function QueriesPage({ queries, topQueries, topTopics, queryTrend }) {
  return (
    <div className="pageStack">
      <ChartCard title="Recent queries" subtitle="Latest prompts sent through the workspace">
        <div className="listPanel">
          {queries.length ? (
            queries.slice().reverse().slice(0, 8).map((query) => (
              <div key={query.id} className="requestRow">
                <div>
                  <strong>{query.content}</strong>
                  <p>{query.userKey}</p>
                </div>
                <div className="requestMeta">
                  <span className="pill">
                    {new Date(query.timestamp).toLocaleDateString()}
                  </span>
                </div>
              </div>
            ))
          ) : (
            <div className="emptyStateCard">
              <strong>No queries yet</strong>
              <span>Search activity will appear here after people start chatting.</span>
            </div>
          )}
        </div>
      </ChartCard>

      <div className="splitLayout">
        <ChartCard title="Top queries" subtitle="Prompts referenced most often">
          <div className="rankList">
            {topQueries.map((query) => (
              <div key={query.id} className="rankItem">
                <strong>{query.content}</strong>
                <span>{query.userKey}</span>
              </div>
            ))}
          </div>
        </ChartCard>

        <ChartCard title="Most searched topics" subtitle="Frequent keywords">
          <div className="rankList">
            {topTopics.map((topic) => (
              <div key={topic.topic} className="rankItem">
                <strong>{topic.topic}</strong>
                <span>{topic.value} hits</span>
              </div>
            ))}
          </div>
        </ChartCard>
      </div>

      <ChartCard title="Query trend" subtitle="Daily volumes in the current browser workspace">
        <div className="rankList">
          {queryTrend.map((item) => (
            <div key={item.label} className="rankItem">
              <strong>{item.label}</strong>
              <span>{item.value} queries</span>
            </div>
          ))}
        </div>
      </ChartCard>
    </div>
  );
}
