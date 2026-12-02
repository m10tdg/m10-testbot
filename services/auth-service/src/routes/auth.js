// Sign-in for tenant users (the normal M10 sign-in page).
import { pool } from "../db.js";
import { forbidden, unauthorized } from "../lib/httpError.js";
import { verifyPassword } from "../lib/passwords.js";
import { Audience, signToken } from "../lib/tokens.js";
import { requireEmail, requireString } from "../lib/validation.js";

const USER_COLUMNS = `
  u.id, u.name, u.email, u.role, u.status, u.password_hash,
  t.id AS tenant_id, t.name AS tenant_name, t.slug AS tenant_slug`;

function toUserResponse(row) {
  return {
    id: row.id,
    name: row.name,
    email: row.email,
    role: row.role,
    tenant: { id: row.tenant_id, name: row.tenant_name, slug: row.tenant_slug },
  };
}

export async function login(req, res) {
  const email = requireEmail(req.body?.email);
  const password = requireString(req.body?.password, "password");

  const result = await pool.query(
    `SELECT ${USER_COLUMNS}
     FROM users u JOIN tenants t ON t.id = u.tenant_id
     WHERE u.email = $1`,
    [email]
  );
  const user = result.rows[0];
  const passwordMatches = await verifyPassword(password, user?.password_hash);
  if (!user || !passwordMatches) throw unauthorized();
  // Only after the password matched, so this does not reveal which emails exist.
  if (user.status !== "active") {
    throw forbidden("This account has been deactivated. Contact your workspace admin.");
  }

  await pool.query(`UPDATE users SET last_login_at = now() WHERE id = $1`, [user.id]);
  const token = signToken(Audience.TENANT, user.id, {
    tenantId: user.tenant_id,
    role: user.role,
  });
  res.json({ token, user: toUserResponse(user) });
}

export async function getCurrentUser(req, res) {
  const result = await pool.query(
    `SELECT ${USER_COLUMNS}
     FROM users u JOIN tenants t ON t.id = u.tenant_id
     WHERE u.id = $1`,
    [req.auth.sub]
  );
  if (!result.rows[0] || result.rows[0].status !== "active") {
    throw unauthorized("Account no longer exists or has been deactivated");
  }
  res.json({ user: toUserResponse(result.rows[0]) });
}

// Members of the caller's own tenant, for dashboards that need to show who did
// what. Only names and roles: emails stay with user management.
export async function listTenantUsers(req, res) {
  const result = await pool.query(
    `SELECT id, name, role, created_at
     FROM users
     WHERE tenant_id = $1
     ORDER BY name`,
    [req.auth.tenantId]
  );
  res.json({ items: result.rows });
}
