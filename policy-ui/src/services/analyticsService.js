import API from "./api";
import { getDocumentInventory, loadAllPersistedChatStates } from "./chatService";
import { loadAllRequests } from "./hrService";

const STOP_WORDS = new Set([
  "the",
  "a",
  "an",
  "and",
  "or",
  "to",
  "of",
  "for",
  "in",
  "on",
  "with",
  "about",
  "what",
  "how",
  "is",
  "are",
  "my",
  "our",
  "can",
  "does",
  "policy",
  "document",
]);

function groupByDay(items, key) {
  const grouped = new Map();

  items.forEach((item) => {
    const label = new Date(item[key] || Date.now()).toLocaleDateString("en-US", {
      month: "short",
      day: "numeric",
    });
    grouped.set(label, (grouped.get(label) || 0) + 1);
  });

  return Array.from(grouped.entries()).map(([label, value]) => ({ label, value }));
}

function rankWords(queries) {
  const counts = new Map();

  queries.forEach((query) => {
    query.content
      .toLowerCase()
      .split(/[^a-z0-9]+/)
      .filter((word) => word && word.length > 2 && !STOP_WORDS.has(word))
      .forEach((word) => counts.set(word, (counts.get(word) || 0) + 1));
  });

  return Array.from(counts.entries())
    .sort((left, right) => right[1] - left[1])
    .slice(0, 6)
    .map(([topic, value]) => ({ topic, value }));
}

function buildUsers(records, requests) {
  const userMap = new Map();

  records.forEach(({ userKey, state }) => {
    const queries = state.sessions.flatMap((session) =>
      session.messages.filter((message) => message.role === "user")
    );
    const documents = getDocumentInventory(state);
    const lastActivity = [...queries, ...documents]
      .map((item) => item.timestamp || item.lastReferencedAt || item.addedAt)
      .filter(Boolean)
      .sort()
      .at(-1);

    userMap.set(userKey, {
      id: userKey,
      name: userKey,
      queries: queries.length,
      documents: documents.length,
      requests: requests.filter((request) => request.requesterId === userKey).length,
      lastActivity,
    });
  });

  requests.forEach((request) => {
    if (!userMap.has(request.requesterId)) {
      userMap.set(request.requesterId, {
        id: request.requesterId,
        name: request.requesterName || request.requesterId,
        queries: 0,
        documents: 0,
        requests: 1,
        lastActivity: request.updatedAt || request.createdAt,
      });
    }
  });

  return Array.from(userMap.values()).sort(
    (left, right) =>
      new Date(right.lastActivity || 0).getTime() - new Date(left.lastActivity || 0).getTime()
  );
}

export function buildAnalyticsSnapshot() {
  const chatRecords = loadAllPersistedChatStates();
  const requests = loadAllRequests();
  const queries = chatRecords.flatMap(({ userKey, state }) =>
    state.sessions.flatMap((session) =>
      session.messages
        .filter((message) => message.role === "user")
        .map((message) => ({ ...message, userKey }))
    )
  );
  const documents = chatRecords.flatMap(({ state }) => getDocumentInventory(state));
  const users = buildUsers(chatRecords, requests);
  const today = new Date().toDateString();

  return {
    users,
    requests,
    documents,
    queries,
    metrics: [
      { label: "Total users", value: users.length || 1, tone: "blue" },
      { label: "Active users", value: users.filter((user) => user.lastActivity).length, tone: "teal" },
      {
        label: "Queries today",
        value: queries.filter((query) => new Date(query.timestamp || 0).toDateString() === today).length,
        tone: "purple",
      },
      { label: "Documents uploaded", value: documents.length, tone: "slate" },
    ],
    queryTrend: groupByDay(queries, "timestamp"),
    documentUsage: documents
      .slice()
      .sort((left, right) => (right.references || 0) - (left.references || 0))
      .slice(0, 6)
      .map((document) => ({
        label: document.name.length > 18 ? `${document.name.slice(0, 18)}...` : document.name,
        value: document.references || 1,
      })),
    userActivity: users.slice(0, 6).map((user) => ({
      label: user.name,
      value: user.queries + user.requests,
    })),
    topQueries: queries.slice(-5).reverse(),
    topTopics: rankWords(queries),
  };
}

export async function getAdminAnalytics() {
  const response = await API.get("/analytics/admin");
  return response.data || {};
}

export async function getHrAnalytics() {
  const response = await API.get("/analytics/hr");
  return response.data || {};
}
