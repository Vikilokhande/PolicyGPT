import { useNavigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext";

export default function ManagementMenu() {
  const { user } = useAuth();
  const navigate = useNavigate();
  const canAccessManagement = user?.role === "management";

  return (
    <div className="menuSectionStack">
      <section className="menuSection">
        <h3>Management workspace</h3>
        <p>Open the management route without changing the existing assistant workflow.</p>
        <button
          type="button"
          className="menuPrimaryButton"
          disabled={!canAccessManagement}
          onClick={() => navigate("/management")}
        >
          Open management view
        </button>
        {!canAccessManagement ? (
          <div className="emptyMiniState">
            <strong>Management access required</strong>
            <p>Your current account can still use the employee chat interface.</p>
          </div>
        ) : null}
      </section>

      <section className="menuSection">
        <h3>Current role</h3>
        <p>{user?.role || "employee"}</p>
      </section>
    </div>
  );
}
