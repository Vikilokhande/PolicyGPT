export function normalizeRole(role) {
  const normalizedRole = (role || "").toLowerCase().trim();

  if (normalizedRole === "management") {
    return "admin";
  }

  return normalizedRole;
}

export function isManagementRole(role) {
  return ["admin", "hr"].includes(normalizeRole(role));
}

export function getDashboardPath(role) {
  const normalizedRole = normalizeRole(role);

  if (normalizedRole === "hr") {
    return "/hr/dashboard";
  }

  if (normalizedRole === "admin") {
    return "/admin";
  }

  return "/employee/chat";
}

export function canAccessRole(userRole, allowedRoles = []) {
  if (!allowedRoles?.length) {
    return true;
  }

  const role = normalizeRole(userRole);

  return allowedRoles.some((allowedRole) => normalizeRole(allowedRole) === role);
}
