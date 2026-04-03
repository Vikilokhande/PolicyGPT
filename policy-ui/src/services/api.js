import axios from "axios";

export const API_BASE_URL =
  process.env.REACT_APP_API_URL || "http://127.0.0.1:8000";

export const AUTH_STORAGE_KEY = "policygpt-auth-user";

const API = axios.create({
  baseURL: API_BASE_URL,
  timeout: 60000,
});

API.interceptors.request.use((config) => {
  const savedUser = localStorage.getItem(AUTH_STORAGE_KEY);

  if (!savedUser) {
    return config;
  }

  try {
    const user = JSON.parse(savedUser);

    if (user?.token) {
      config.headers = {
        ...config.headers,
        Authorization: `Bearer ${user.token}`,
      };
    }
  } catch {
    localStorage.removeItem(AUTH_STORAGE_KEY);
  }

  return config;
});

API.interceptors.response.use(
  (response) => response,
  (error) => Promise.reject(normalizeApiError(error))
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
