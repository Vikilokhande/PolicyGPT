import { BrowserRouter } from "react-router-dom";
import { AuthProvider } from "../context/AuthContext";

export default function AppProviders({ children }) {
  return (
    <AuthProvider>
      <BrowserRouter>{children}</BrowserRouter>
    </AuthProvider>
  );
}
