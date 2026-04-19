export function normalizeRole(role) {
  const normalizedRole = (role || "").toLowerCase().trim();

  if (normalizedRole === "management") {
    return "admin";
  }

  if (["admin", "hr", "employee"].includes(normalizedRole)) {
    return normalizedRole;
  }

  return "employee";
}

export function isManagementRole(role) {
  return ["admin", "hr"].includes(normalizeRole(role));
}

export function getDashboardPath(role) {
  const normalizedRole = normalizeRole(role);

  if (normalizedRole === "hr") {
    return "/hr/chat";
  }

  if (normalizedRole === "admin") {
    return "/admin/chat";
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
