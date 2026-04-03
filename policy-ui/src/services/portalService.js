const REQUEST_STORAGE_PREFIX = "docktalk-requests";

function getStorageKey(user) {
  return `${REQUEST_STORAGE_PREFIX}:${user?.employee_id || user?.username || "guest"}`;
}

export function loadRequests(user) {
  const raw = localStorage.getItem(getStorageKey(user));

  if (!raw) {
    return [];
  }

  try {
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    localStorage.removeItem(getStorageKey(user));
    return [];
  }
}

export function saveRequests(user, requests) {
  localStorage.setItem(getStorageKey(user), JSON.stringify(requests));
}

export function createRequest({ type, subject, details, user }) {
  const now = new Date().toISOString();

  return {
    id: `req_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
    type,
    subject,
    details,
    status: "open",
    createdAt: now,
    updatedAt: now,
    requester: user?.name || user?.username || "Employee",
  };
}
