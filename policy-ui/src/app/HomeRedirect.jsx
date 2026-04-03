import { Navigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext";
import { getDashboardPath } from "../utils/roles";

export default function HomeRedirect() {
  const { user, loading } = useAuth();

  if (loading) {
    return <div className="loading">Loading application...</div>;
  }

  if (!user) {
    return <Navigate to="/login" replace />;
  }

  return <Navigate to={getDashboardPath(user.role)} replace />;
}
