import API, { getAuthHeaders } from "./api";

/**
 * Fetch all HR requests (with nested replies) from the backend.
 * Admin/HR see all; employees see only their own.
 */
export async function fetchAllRequests(token) {
  try {
    const response = await API.get("/hr/requests", {
      headers: getAuthHeaders(token),
    });
    return response.data?.requests || [];
  } catch (error) {
    console.error("[hrService] fetchAllRequests failed:", error?.message || error);
    throw error;
  }
}

/**
 * Create a new HR request via backend API.
 */
export async function createHrRequest({ subject, description, priority }, token) {
  try {
    const response = await API.post(
      "/hr/requests",
      {
        subject: subject.trim(),
        description: (description || "").trim(),
        priority: (priority || "medium").trim(),
      },
      { headers: getAuthHeaders(token) }
    );
    return response.data?.request || null;
  } catch (error) {
    console.error("[hrService] createHrRequest failed:", error?.message || error);
    const detail =
      error?.response?.data?.detail ||
      error?.message ||
      "Unable to submit the HR request. Please try again.";
    const wrapped = new Error(detail);
    wrapped.status = error?.response?.status;
    throw wrapped;
  }
}

/**
 * Reply to an HR request. Stores in hr_replies table.
 */
export async function replyToHrRequest(requestId, message, token) {
  const response = await API.post(
    "/hr/reply",
    {
      request_id: requestId,
      message: message.trim(),
    },
    { headers: getAuthHeaders(token) }
  );
  return response.data?.reply || null;
}

/**
 * Update the status of an HR request.
 */
export async function updateHrRequestStatus(requestId, status, token) {
  const response = await API.post(
    "/hr/requests/status",
    {
      request_id: requestId,
      status: status.trim(),
    },
    { headers: getAuthHeaders(token) }
  );
  return response.data?.request || null;
}
