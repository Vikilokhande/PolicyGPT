import pymysql

conn = pymysql.connect(
    host='127.0.0.1',
    port=3307,
    user='root',
    password='Manohar@45',
    database='policy_ai',
    charset='utf8mb4'
)
cur = conn.cursor()

# Fix admin user (id=43) - set to admin portal_role
cur.execute("UPDATE users SET portal_role='admin', role='management' WHERE username='admin'")
print(f"Updated admin: {cur.rowcount} rows")

# Fix superadmin user (id=44)
cur.execute("UPDATE users SET portal_role='admin', role='management' WHERE username='superadmin'")
print(f"Updated superadmin: {cur.rowcount} rows")

# Fix rahul_admin user (id=41)
cur.execute("UPDATE users SET portal_role='admin', role='management' WHERE username='rahul_admin'")
print(f"Updated rahul_admin: {cur.rowcount} rows")

conn.commit()
print("COMMITTED")

# Verify
cur.execute("SELECT id, username, role, portal_role FROM users WHERE username IN ('admin','superadmin','rahul_admin')")
rows = cur.fetchall()
for r in rows:
    print("VERIFIED:", r)

conn.close()
print("Done!")
