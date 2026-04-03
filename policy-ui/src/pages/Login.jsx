import { useState } from "react";
import { LoaderCircle } from "lucide-react";
import { Link, Navigate, useLocation, useNavigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext";
import { loginUser } from "../services/authService";
import { getDashboardPath } from "../utils/roles";

export default function Login() {
  const { user, login, loading: authLoading } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const [form, setForm] = useState({
    username: "",
    password: "",
  });
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  if (!authLoading && user) {
    return <Navigate to={getDashboardPath(user.role)} replace />;
  }

  const redirectTo =
    location.state?.from?.pathname &&
    location.state.from.pathname !== "/login" &&
    location.state.from.pathname !== "/register"
      ? location.state.from.pathname
      : null;

  const handleSubmit = async (event) => {
    event.preventDefault();
    setError("");

    const username = form.username.trim();

    if (!username || !form.password) {
      setError("Enter your username and password.");
      return;
    }

    setLoading(true);

    try {
      const authUser = await loginUser({
        username,
        password: form.password,
      });

      login(authUser);
      navigate(redirectTo || getDashboardPath(authUser.role), { replace: true });
    } catch (requestError) {
      const errorMessage =
        requestError?.code === "ECONNABORTED" ||
        /timeout/i.test(requestError?.message || "")
          ? "Server slow please retry."
          : requestError.response?.data?.detail ||
            requestError.message ||
            "Login failed.";

      setError(
        errorMessage
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="authPage">
      <form className="authCard" onSubmit={handleSubmit}>
        <div className="authBrand">
          <span className="authBrandBadge">DockTalk Assistant</span>
          <h1>Welcome back</h1>
          <p className="authSubtitle">Enterprise Document Intelligence Platform</p>
        </div>

        <label className="authLabel">Username</label>
        <input
          className="authInput"
          value={form.username}
          onChange={(event) =>
            setForm((previous) => ({
              ...previous,
              username: event.target.value,
            }))
          }
          placeholder="Username"
          disabled={loading}
        />

        <label className="authLabel">Password</label>
        <input
          type="password"
          className="authInput"
          value={form.password}
          onChange={(event) =>
            setForm((previous) => ({
              ...previous,
              password: event.target.value,
            }))
          }
          placeholder="Password"
          disabled={loading}
        />

        {error ? <p className="authError">{error}</p> : null}

        <button className="authButton" type="submit" disabled={loading}>
          {loading ? <LoaderCircle size={16} className="spin" /> : null}
          {loading ? "Signing In..." : "Sign In"}
        </button>

        <p className="authFooter">
          No account? <Link to="/register">Create one</Link>
        </p>
      </form>
    </div>
  );
}
