import axios from "axios";

export const API_BASE_URL =
  process.env.REACT_APP_API_URL || "http://127.0.0.1:8000";

export const AUTH_STORAGE_KEY = "policygpt-auth-user";
export const TOKEN_STORAGE_KEY = "token";

const API = axios.create({
  baseURL: API_BASE_URL,
  timeout: 60000,
});

export function resolveStoredToken() {
  const directToken = localStorage.getItem(TOKEN_STORAGE_KEY);

  if (directToken) {
    return directToken;
  }

  const savedUser = localStorage.getItem(AUTH_STORAGE_KEY);

  if (!savedUser) {
    return "";
  }

  try {
    const user = JSON.parse(savedUser);
    return user?.token || "";
  } catch {
    localStorage.removeItem(AUTH_STORAGE_KEY);
    return "";
  }
}

API.interceptors.request.use((config) => {
  const token = resolveStoredToken();

  if (!token) {
    return config;
  }

  config.headers = {
    ...config.headers,
    Authorization: config.headers?.Authorization || `Bearer ${token}`,
  };

  return config;
});

API.interceptors.response.use(
  (response) => response,
  (error) => {
    const normalized = normalizeApiError(error);

    if (error?.response?.status === 401) {
      normalized.isAuthError = true;
      normalized.status = 401;
    }

    return Promise.reject(normalized);
  }
);

export function getAuthHeaders(token) {
  return token
    ? {
        Authorization: `Bearer ${token}`,
      }
    : {};
}

export function getApiErrorMessage(error, fallback = "Something went wrong.") {
  return (
    error?.response?.data?.message ||
    error?.response?.data?.detail ||
    error?.message ||
    fallback
  );
}

function normalizeApiError(error) {
  if (!error) {
    return new Error("Request failed.");
  }

  if (error instanceof Error) {
    error.message = getApiErrorMessage(error, error.message);
    return error;
  }

  return new Error(getApiErrorMessage(error));
}

export default API;
