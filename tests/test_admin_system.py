import pytest

def test_analytics_boundary(client, employee_token, admin_token):
    # Endpoints logic check for Admin
    employee_headers = {"Authorization": f"Bearer {employee_token}"}
    admin_headers = {"Authorization": f"Bearer {admin_token}"}
    
    # Try employee access to /analytics
    resp_emp = client.get("/analytics/admin", headers=employee_headers)
    assert resp_emp.status_code in [403, 401], f"Expected 403 Forbidden for employee, got {resp_emp.status_code}"
    
    # Try admin access
    resp_admin = client.get("/analytics/admin", headers=admin_headers)
    assert resp_admin.status_code == 200, f"Expected 200 OK for admin, got {resp_admin.status_code}"

def test_system_health_boundary(client, employee_token, admin_token):
    employee_headers = {"Authorization": f"Bearer {employee_token}"}
    admin_headers = {"Authorization": f"Bearer {admin_token}"}
    
    resp_emp = client.get("/system/health", headers=employee_headers)
    assert resp_emp.status_code in [403, 401], f"Expected 403 Forbidden for employee, got {resp_emp.status_code}"
    
    resp_admin = client.get("/system/health", headers=admin_headers)
    assert resp_admin.status_code == 200, f"Expected 200 OK for admin, got {resp_admin.status_code}"
