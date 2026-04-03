import { createContext, useContext, useEffect, useMemo, useState } from "react";
import {
  clearStoredUser,
  getCurrentUser,
  STORAGE_KEY,
} from "../services/authService";

const AuthContext = createContext(null);

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const saved = localStorage.getItem(STORAGE_KEY);

    if (!saved) {
      setLoading(false);
      return;
    }

    let parsedUser;

    try {
      parsedUser = JSON.parse(saved);
      setUser(parsedUser);
    } catch {
      clearStoredUser();
      setLoading(false);
      return;
    }

    if (!parsedUser?.token) {
      clearStoredUser();
      setLoading(false);
      return;
    }

    getCurrentUser()
      .then((profile) => {
        const mergedUser = {
          ...parsedUser,
          ...profile,
          token: parsedUser.token,
        };

        setUser(mergedUser);
        localStorage.setItem(STORAGE_KEY, JSON.stringify(mergedUser));
      })
      .catch(() => {
        setUser(null);
        clearStoredUser();
      })
      .finally(() => {
        setLoading(false);
      });
  }, []);

  const value = useMemo(
    () => ({
      user,
      loading,
      isAuthenticated: !!user,
      role: user?.role,
      token: user?.token,
      login: (authUser) => {
        setUser(authUser);
        localStorage.setItem(STORAGE_KEY, JSON.stringify(authUser));
      },
      logout: () => {
        setUser(null);
        clearStoredUser();
      },
    }),
    [loading, user]
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth() {
  const context = useContext(AuthContext);

  if (!context) {
    throw new Error("useAuth must be used inside AuthProvider");
  }

  return context;
}
