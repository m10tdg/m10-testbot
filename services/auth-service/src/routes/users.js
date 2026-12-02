// User management for tenant admins: invite, edit, deactivate and remove the
// members of their own workspace. Invited users get an email with a link to set
// their password (see ../lib/invites.js), then sign in normally.
import { pool, withTransaction } from "../db.js";
import { HttpError, badRequest, conflict, forbidden, unauthorized } from "../lib/httpError.js";
import { AccountKind, createSetupLink, sendInvite } from "../lib/invites.js";
import { generatePassword, hashPassword } from "../lib/passwords.js";
import { assertSeatsAvailable, lockTenant } from "../lib/licensing.js";
import { requireEmail, requireString } from "../lib/validation.js";

const UNIQUE_VIOLATION = "23505";
const UUID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const MAX_NAME_LENGTH = 120;

export const ROLES = Object.freeze({
  admin: "Admin",
  test_engineer: "Test Engineer",
  developer: "Developer",
  standard_user: "Standard User",
});
const STATUSES = ["active", "inactive"];

const USER_FIELDS = `id, name, email, role, status, created_at, last_login_at, password_set_at, invited_by`;

function toManagedUser(row) {
  return {
    id: row.id,
    name: row.name,
    email: row.email,
    role: row.role,
    status: row.status,
    // Invited users who have not set their password yet.
    pending: row.password_set_at === null,
    createdAt: row.created_at,
    lastLoginAt: row.last_login_at,
    passwordSetAt: row.password_set_at,
    invitedBy: row.invited_by,
  };
}

function requireName(value) {
  const name = requireString(value, "name");
  if (name.length > MAX_NAME_LENGTH) throw badRequest(`name must be at most ${MAX_NAME_LENGTH} characters`);
  return name;
}

function requireRole(value) {
  if (typeof value !== "string" || !Object.hasOwn(ROLES, value)) {
    throw badRequest(`role must be one of: ${Object.keys(ROLES).join(", ")}`);
  }
  return value;
}

function requireUserId(value) {
  if (typeof value !== "string" || !UUID_PATTERN.test(value)) throw badRequest("user id must be a valid UUID");
  return value;
}

const notFound = () => new HttpError(404, "User not found");

/**
 * Runs after requireTenantUser. Re-reads the caller from the database, so an
 * admin who was demoted or deactivated loses access at once, not when their
 * token expires.
 */
export async function requireTenantAdmin(req, res, next) {
  try {
    const result = await pool.query(
      `SELECT u.id, u.name, u.role, u.status, u.tenant_id, t.name AS tenant_name
       FROM users u JOIN tenants t ON t.id = u.tenant_id
       WHERE u.id = $1`,
      [req.auth.sub]
    );
    const caller = result.rows[0];
    if (!caller || caller.status !== "active" || caller.tenant_id !== req.auth.tenantId) {
      throw unauthorized("Session is invalid or has expired");
    }
    if (caller.role !== "admin") throw forbidden("Only workspace admins can manage users");
    req.admin = caller;
    next();
  } catch (err) {
    next(err);
  }
}

async function sendSetupEmail({ user, passwordHash, admin, intro }) {
  await sendInvite({
    to: user.email,
    name: user.name,
    link: createSetupLink(AccountKind.USER, user.id, passwordHash),
    intro: intro ?? `${admin.name} added you to ${admin.tenant_name} on M10 Platform as ${ROLES[user.role]}.`,
  });
}

export async function listUsers(req, res) {
  const result = await pool.query(
    `SELECT ${USER_FIELDS} FROM users WHERE tenant_id = $1 ORDER BY created_at, name`,
    [req.admin.tenant_id]
  );
  res.json({ items: result.rows.map(toManagedUser) });
}

// Creates the account with an unusable random password and emails a set-password
// link. If the email cannot be sent, the account is not created.
export async function createUser(req, res) {
  const name = requireName(req.body?.name);
  const email = requireEmail(req.body?.email);
  const role = requireRole(req.body?.role ?? "standard_user");
  const passwordHash = await hashPassword(generatePassword());

  try {
    const user = await withTransaction(async (client) => {
      // Every account that is not deactivated takes a license seat.
      await lockTenant(client, req.admin.tenant_id);
      await assertSeatsAvailable(client, req.admin.tenant_id);
      const result = await client.query(
        `INSERT INTO users (tenant_id, name, email, password_hash, role, invited_by, password_set_at)
         VALUES ($1, $2, $3, $4, $5, $6, NULL)
         RETURNING ${USER_FIELDS}`,
        [req.admin.tenant_id, name, email, passwordHash, role, req.admin.id]
      );
      await sendSetupEmail({ user: result.rows[0], passwordHash, admin: req.admin });
      return result.rows[0];
    });
    res.status(201).json({ user: toManagedUser(user) });
  } catch (err) {
    if (err.code === UNIQUE_VIOLATION) throw conflict("A user with this email already exists");
    throw err;
  }
}

/**
 * Loads a user of the admin's tenant and the tenant's active admins, locked, so
 * two concurrent changes can never leave the workspace without an admin.
 */
async function lockTarget(client, tenantId, userId) {
  const admins = await client.query(
    `SELECT id FROM users WHERE tenant_id = $1 AND role = 'admin' AND status = 'active' FOR UPDATE`,
    [tenantId]
  );
  const target = await client.query(
    `SELECT ${USER_FIELDS} FROM users WHERE id = $1 AND tenant_id = $2 FOR UPDATE`,
    [userId, tenantId]
  );
  if (!target.rows[0]) throw notFound();
  return { user: target.rows[0], activeAdmins: admins.rows.map((r) => r.id) };
}

function assertKeepsAnAdmin(activeAdmins, user, stillActiveAdmin) {
  const wasActiveAdmin = activeAdmins.includes(user.id);
  if (wasActiveAdmin && !stillActiveAdmin && activeAdmins.length <= 1) {
    throw conflict("The workspace needs at least one active admin");
  }
}

export async function updateUser(req, res) {
  const userId = requireUserId(req.params.userId);
  const body = req.body ?? {};
  const changes = {};
  if (body.name !== undefined) changes.name = requireName(body.name);
  if (body.role !== undefined) changes.role = requireRole(body.role);
  if (body.status !== undefined) {
    if (!STATUSES.includes(body.status)) throw badRequest(`status must be one of: ${STATUSES.join(", ")}`);
    changes.status = body.status;
  }
  if (Object.keys(changes).length === 0) throw badRequest("Nothing to update: send name, role or status");

  const isSelf = userId === req.admin.id;
  if (isSelf && changes.role !== undefined && changes.role !== "admin") {
    throw badRequest("You cannot change your own role");
  }
  if (isSelf && changes.status === "inactive") throw badRequest("You cannot deactivate your own account");

  const updated = await withTransaction(async (client) => {
    await lockTenant(client, req.admin.tenant_id);
    const { user, activeAdmins } = await lockTarget(client, req.admin.tenant_id, userId);
    const role = changes.role ?? user.role;
    const status = changes.status ?? user.status;
    assertKeepsAnAdmin(activeAdmins, user, role === "admin" && status === "active");
    if (user.status === "inactive" && status === "active") {
      await assertSeatsAvailable(client, req.admin.tenant_id);
    }

    const result = await client.query(
      `UPDATE users SET name = $1, role = $2, status = $3 WHERE id = $4
       RETURNING ${USER_FIELDS}`,
      [changes.name ?? user.name, role, status, user.id]
    );
    return result.rows[0];
  });
  res.json({ user: toManagedUser(updated) });
}

export async function deleteUser(req, res) {
  const userId = requireUserId(req.params.userId);
  if (userId === req.admin.id) throw badRequest("You cannot remove your own account");

  await withTransaction(async (client) => {
    const { user, activeAdmins } = await lockTarget(client, req.admin.tenant_id, userId);
    assertKeepsAnAdmin(activeAdmins, user, false);
    await client.query(`DELETE FROM users WHERE id = $1`, [user.id]);
  });
  res.status(204).end();
}

// Emails a new set-password link. The current password keeps working until the
// link is used, so this is safe for both pending invitations and password resets.
export async function resendInvite(req, res) {
  const userId = requireUserId(req.params.userId);
  const result = await pool.query(
    `SELECT ${USER_FIELDS}, password_hash FROM users WHERE id = $1 AND tenant_id = $2`,
    [userId, req.admin.tenant_id]
  );
  const user = result.rows[0];
  if (!user) throw notFound();
  if (user.status !== "active") throw badRequest("Activate the account before sending it a link");

  await sendSetupEmail({
    user,
    passwordHash: user.password_hash,
    admin: req.admin,
    intro:
      user.password_set_at === null
        ? undefined
        : `${req.admin.name} sent you a link to set a new password for your ${req.admin.tenant_name} account on M10 Platform.`,
  });
  res.json({ sent: true });
}
