import { Suspense, lazy } from "react";
import { Navigate, Route, Routes } from "react-router-dom";
import ProtectedRoute from "../utils/ProtectedRoute";
import UnauthorizedPage from "./UnauthorizedPage";

const HomePage = lazy(() => import("../pages/HomePage"));
const EmployeeDashboard = lazy(() => import("../pages/EmployeeDashboard"));
const AdminDashboard = lazy(() => import("../pages/AdminDashboard"));
const HRWorkspace = lazy(() => import("../pages/HRWorkspace"));
const Login = lazy(() => import("../pages/Login"));
const Register = lazy(() => import("../pages/Register"));
const VoiceAssistantPage = lazy(() => import("../pages/VoiceAssistantPage"));
const EvaluationDashboard = lazy(() => import("../evaluation/EvaluationDashboard"));

export default function AppRoutes() {
  return (
    <Suspense fallback={<div className="loading">Loading workspace...</div>}>
      <Routes>
        {/* Root: redirect based on role */}
        <Route path="/" element={<HomePage />} />
        <Route path="/login" element={<Login />} />
        <Route path="/register" element={<Register />} />
        <Route path="/unauthorized" element={<UnauthorizedPage />} />

        <Route
          path="/voice"
          element={
            <ProtectedRoute allowedRoles={["employee", "admin", "hr"]}>
              <VoiceAssistantPage />
            </ProtectedRoute>
          }
        />

        {/* Employee dashboard */}
        <Route
          path="/employee/*"
          element={
            <ProtectedRoute allowedRoles={["employee"]}>
              <EmployeeDashboard />
            </ProtectedRoute>
          }
        />

        {/* Admin dashboard */}
        <Route
          path="/admin/*"
          element={
            <ProtectedRoute allowedRoles={["admin"]}>
              <AdminDashboard />
            </ProtectedRoute>
          }
        />

        {/* HR workspace */}
        <Route
          path="/hr/*"
          element={
            <ProtectedRoute allowedRoles={["hr"]}>
              <HRWorkspace />
            </ProtectedRoute>
          }
        />

        {/* Evaluation Dashboard — standalone, does NOT touch the RAG pipeline */}
        <Route
          path="/evaluation-dashboard"
          element={
            <ProtectedRoute allowedRoles={["admin", "hr"]}>
              <EvaluationDashboard />
            </ProtectedRoute>
          }
        />

        {/* Legacy redirects */}
        <Route path="/management/*" element={<Navigate to="/" replace />} />
        <Route path="/chat" element={<Navigate to="/" replace />} />

        {/* Catch-all */}
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </Suspense>
  );
}
