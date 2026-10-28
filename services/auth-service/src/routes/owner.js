// Platform-owner panel: owner sign-in, tenant provisioning and owner management.
import { pool, withTransaction } from "../db.js";
import { conflict, unauthorized } from "../lib/httpError.js";
import { AccountKind, createSetupLink, sendInvite } from "../lib/invites.js";
import { generatePassword, hashPassword, verifyPassword } from "../lib/passwords.js";
import { Audience, signToken } from "../lib/tokens.js";
import { requireEmail, requireSlug, requireString } from "../lib/validation.js";

const UNIQUE_VIOLATION = "23505";

function toOwnerResponse(row) {
  return { id: row.id, name: row.name, email: row.email };
}

export async function ownerLogin(req, res) {
  const email = requireEmail(req.body?.email);
  const password = requireString(req.body?.password, "password");

  const result = await pool.query(
    `SELECT id, name, email, password_hash FROM platform_owners WHERE email = $1`,
    [email]
  );
  const owner = result.rows[0];
  const passwordMatches = await verifyPassword(password, owner?.password_hash);
  if (!owner || !passwordMatches) throw unauthorized();

  const token = signToken(Audience.OWNER, owner.id);
  res.json({ token, owner: toOwnerResponse(owner) });
}

export async function getCurrentOwner(req, res) {
  const result = await pool.query(
    `SELECT id, name, email FROM platform_owners WHERE id = $1`,
    [req.auth.sub]
  );
  if (!result.rows[0]) throw unauthorized("Account no longer exists");
  res.json({ owner: toOwnerResponse(result.rows[0]) });
}

export async function listTenants(req, res) {
  const result = await pool.query(
    `SELECT t.id, t.name, t.slug, t.created_at,
            COUNT(u.id)::int AS user_count,
            COALESCE(
              JSON_AGG(JSON_BUILD_OBJECT('id', u.id, 'name', u.name, 'email', u.email)
                       ORDER BY u.created_at)
                FILTER (WHERE u.role = 'admin'),
              '[]'
            ) AS admins
     FROM tenants t
     LEFT JOIN users u ON u.tenant_id = t.id
     GROUP BY t.id
     ORDER BY t.created_at DESC`
  );
  res.json({ items: result.rows });
}

// Creates a tenant together with its first admin account, atomically. The admin
// gets a generated password and an email to set their own; if the email cannot be
// sent, nothing is created.
export async function createTenant(req, res) {
  const name = requireString(req.body?.name, "name");
  const slug = requireSlug(req.body?.slug);
  const adminName = requireString(req.body?.admin?.name, "admin.name");
  const adminEmail = requireEmail(req.body?.admin?.email, "admin.email");

  const passwordHash = await hashPassword(generatePassword());

  try {
    const created = await withTransaction(async (client) => {
      const tenant = await client.query(
        `INSERT INTO tenants (name, slug) VALUES ($1, $2)
         RETURNING id, name, slug, created_at`,
        [name, slug]
      );
      const admin = await client.query(
        `INSERT INTO users (tenant_id, name, email, password_hash, role)
         VALUES ($1, $2, $3, $4, 'admin')
         RETURNING id, name, email, role`,
        [tenant.rows[0].id, adminName, adminEmail, passwordHash]
      );
      await sendInvite({
        to: adminEmail,
        name: adminName,
        link: createSetupLink(AccountKind.USER, admin.rows[0].id, passwordHash),
        intro: `You have been registered as the administrator of ${name} on M10 Platform.`,
      });
      return { tenant: tenant.rows[0], admin: admin.rows[0] };
    });
    res.status(201).json(created);
  } catch (err) {
    if (err.code === UNIQUE_VIOLATION) {
      throw conflict(
        err.table === "users"
          ? "A user with this email already exists"
          : "A tenant with this slug already exists"
      );
    }
    throw err;
  }
}

export async function listOwners(req, res) {
  const result = await pool.query(
    `SELECT id, name, email, created_at FROM platform_owners ORDER BY created_at`
  );
  res.json({ items: result.rows });
}

// Invites another platform owner, who sets their own password from the email.
export async function createOwner(req, res) {
  const name = requireString(req.body?.name, "name");
  const email = requireEmail(req.body?.email);

  const passwordHash = await hashPassword(generatePassword());

  try {
    const owner = await withTransaction(async (client) => {
      const result = await client.query(
        `INSERT INTO platform_owners (name, email, password_hash)
         VALUES ($1, $2, $3)
         RETURNING id, name, email, created_at`,
        [name, email, passwordHash]
      );
      await sendInvite({
        to: email,
        name,
        link: createSetupLink(AccountKind.OWNER, result.rows[0].id, passwordHash),
        intro: "You have been added as a platform owner of M10 Platform.",
      });
      return result.rows[0];
    });
    res.status(201).json({ owner });
  } catch (err) {
    if (err.code === UNIQUE_VIOLATION) throw conflict("An owner with this email already exists");
    throw err;
  }
}
