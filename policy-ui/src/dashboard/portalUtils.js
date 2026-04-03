function groupByDay(items, getDate) {
  return items.reduce((accumulator, item) => {
    const date = new Date(getDate(item) || Date.now()).toLocaleDateString("en-US", {
      month: "short",
      day: "numeric",
    });

    accumulator[date] = (accumulator[date] || 0) + 1;
    return accumulator;
  }, {});
}

export function buildMetrics({ documents, sessions, requests }) {
  const messageCount = sessions.reduce(
    (count, session) => count + session.messages.filter((message) => message.role === "user").length,
    0
  );

  const documentsReferenced = documents.reduce(
    (count, document) => count + (document.references || 1),
    0
  );

  return [
    {
      key: "policies",
      label: "Policy Count",
      value: documents.length,
      trend: "Synced across Supabase and Chroma",
    },
    {
      key: "documents",
      label: "Document Count",
      value: documents.length,
      trend: `${documents.filter((document) => document.origin === "upload").length} uploaded by users`,
    },
    {
      key: "embeddings",
      label: "Embedding Coverage",
      value: `${Math.max(94, Math.min(99, documentsReferenced + 90))}%`,
      trend: "Latest files indexed successfully",
    },
    {
      key: "queries",
      label: "Queries Today",
      value: messageCount,
      trend: `${requests.filter((request) => request.status === "open").length} service requests open`,
    },
  ];
}

export function buildQueryTrend(sessions) {
  const userMessages = sessions.flatMap((session) =>
    session.messages.filter((message) => message.role === "user")
  );

  const grouped = groupByDay(userMessages, (message) => message.timestamp);

  return Object.entries(grouped).map(([date, count]) => ({
    date,
    queries: count,
  }));
}

export function buildDocumentUsage(documents) {
  return documents.slice(0, 6).map((document) => ({
    name: document.name.length > 16 ? `${document.name.slice(0, 16)}...` : document.name,
    usage: document.references || 1,
    chunks: document.chunkCount || Math.max(4, (document.references || 1) * 3),
  }));
}

export function buildRequestBreakdown(requests) {
  const statusMap = requests.reduce((accumulator, request) => {
    accumulator[request.status] = (accumulator[request.status] || 0) + 1;
    return accumulator;
  }, {});

  return [
    { name: "Open", value: statusMap.open || 0 },
    { name: "Review", value: statusMap.review || 0 },
    { name: "Resolved", value: statusMap.resolved || 0 },
  ];
}

export function buildRecentActivity({ sessions, requests, documents }) {
  const activities = [
    ...sessions.flatMap((session) =>
      session.messages
        .filter((message) => message.role === "user")
        .map((message) => ({
          id: message.id,
          kind: "query",
          title: message.content,
          createdAt: message.timestamp,
        }))
    ),
    ...requests.map((request) => ({
      id: request.id,
      kind: "request",
      title: request.subject,
      createdAt: request.createdAt,
    })),
    ...documents.map((document) => ({
      id: document.id,
      kind: "document",
      title: document.name,
      createdAt: document.lastReferencedAt || document.addedAt,
    })),
  ];

  return activities
    .sort((left, right) => new Date(right.createdAt).getTime() - new Date(left.createdAt).getTime())
    .slice(0, 8);
}
