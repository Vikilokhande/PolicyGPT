import { useState } from "react";
import { LoaderCircle } from "lucide-react";
import { Link, Navigate, useNavigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext";
import { registerUser } from "../services/authService";
import { getDashboardPath } from "../utils/roles";

export default function Register() {
  const { user, login, loading: authLoading } = useAuth();
  const navigate = useNavigate();
  const [form, setForm] = useState({
    employee_id: "",
    name: "",
    username: "",
    email: "",
    phone: "",
    password: "",
    role: "employee",
  });
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  if (!authLoading && user) {
    return <Navigate to={getDashboardPath(user.role)} replace />;
  }

  const handleSubmit = async (event) => {
    event.preventDefault();
    setError("");

    if (!form.username.trim() || !form.password || !form.name.trim()) {
      setError("Name, username, and password are required.");
      return;
    }

    setLoading(true);

    try {
      const authUser = await registerUser({
        ...form,
        employee_id: form.employee_id.trim(),
        name: form.name.trim(),
        username: form.username.trim(),
        email: form.email.trim(),
        phone: form.phone.trim(),
      });

      login(authUser);
      navigate(getDashboardPath(authUser.role), { replace: true });
    } catch (requestError) {
      const errorMessage =
        requestError?.code === "ECONNABORTED" ||
        /timeout/i.test(requestError?.message || "")
          ? "Server slow please retry."
          : requestError.response?.data?.detail ||
            requestError.message ||
            "Registration failed.";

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
          <h1>Create account</h1>
          <p className="authSubtitle">Enterprise Document Intelligence Platform</p>
        </div>

        <label className="authLabel">Employee ID</label>
        <input
          className="authInput"
          value={form.employee_id}
          onChange={(event) =>
            setForm((previous) => ({
              ...previous,
              employee_id: event.target.value,
            }))
          }
        />

        <label className="authLabel">Full Name</label>
        <input
          className="authInput"
          value={form.name}
          onChange={(event) =>
            setForm((previous) => ({
              ...previous,
              name: event.target.value,
            }))
          }
        />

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
        />

        <label className="authLabel">Email</label>
        <input
          className="authInput"
          value={form.email}
          onChange={(event) =>
            setForm((previous) => ({
              ...previous,
              email: event.target.value,
            }))
          }
        />

        <label className="authLabel">Phone</label>
        <input
          className="authInput"
          value={form.phone}
          onChange={(event) =>
            setForm((previous) => ({
              ...previous,
              phone: event.target.value,
            }))
          }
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
        />

        <label className="authLabel">Role</label>
        <select
          className="authInput"
          value={form.role}
          onChange={(event) =>
            setForm((previous) => ({
              ...previous,
              role: event.target.value,
            }))
          }
        >
          <option value="employee">Employee</option>
          <option value="admin">Admin</option>
          <option value="hr">HR</option>
        </select>

        <p className="authFooter">
          Admin and HR accounts keep the existing auth flow while routing into their correct workspace.
        </p>

        {error ? <p className="authError">{error}</p> : null}

        <button className="authButton" type="submit" disabled={loading}>
          {loading ? <LoaderCircle size={16} className="spin" /> : null}
          {loading ? "Creating..." : "Create Account"}
        </button>

        <p className="authFooter">
          Already have an account? <Link to="/login">Login</Link>
        </p>
      </form>
    </div>
  );
}
