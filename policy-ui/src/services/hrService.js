const HR_REQUESTS_STORAGE_KEY = "docktalk-hr-requests";

function readRequests() {
  const raw = localStorage.getItem(HR_REQUESTS_STORAGE_KEY);

  if (!raw) {
    return [];
  }

  try {
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    localStorage.removeItem(HR_REQUESTS_STORAGE_KEY);
    return [];
  }
}

function writeRequests(requests) {
  localStorage.setItem(HR_REQUESTS_STORAGE_KEY, JSON.stringify(requests));
}

export function loadAllRequests() {
  return readRequests().sort(
    (left, right) =>
      new Date(right.updatedAt || right.createdAt).getTime() -
      new Date(left.updatedAt || left.createdAt).getTime()
  );
}

export function getRequestsForUser(user) {
  const userKey = user?.employee_id || user?.username || "";
  return loadAllRequests().filter((request) => request.requesterId === userKey);
}

export function createHrRequest({ subject, description, priority, user }) {
  const now = new Date().toISOString();
  const requesterId = user?.employee_id || user?.username || "employee";
  const request = {
    id: `hr_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`,
    requesterId,
    requesterName: user?.name || user?.username || "Employee",
    requesterEmail: user?.email || "",
    subject,
    description,
    priority,
    status: "open",
    createdAt: now,
    updatedAt: now,
  };

  writeRequests([request, ...readRequests()]);
  return request;
}

export function updateHrRequest(requestId, updates) {
  const next = readRequests().map((request) =>
    request.id === requestId
      ? {
          ...request,
          ...updates,
          updatedAt: new Date().toISOString(),
        }
      : request
  );

  writeRequests(next);
  return next.find((request) => request.id === requestId) || null;
}
