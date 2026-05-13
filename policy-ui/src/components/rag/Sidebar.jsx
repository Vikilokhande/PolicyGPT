export default function Sidebar() {
  // The parent WorkspaceShell already renders the main sidebar.
  // This nested sidebar is removed to match the reference image layout
  // where there's a single slim sidebar on the far left.
  // Returning null preserves the component interface so existing imports don't break.
  return null;
}
