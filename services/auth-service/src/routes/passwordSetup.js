// Set-password page reached from an invitation email. Works for both tenant users
// and platform owners; the token says which kind of account it belongs to.
import { pool } from "../db.js";
import { HttpError } from "../lib/httpError.js";
import { AccountKind, matchesPassword, readSetupToken } from "../lib/invites.js";
import { hashPassword } from "../lib/passwords.js";
import { requirePassword, requireString } from "../lib/validation.js";

const TABLES = {
  [AccountKind.USER]: "users",
  [AccountKind.OWNER]: "platform_owners",
};

const invalidLink = () =>
  new HttpError(410, "This link is invalid or has expired. Ask for a new invitation.");

// Resolves the account a token was issued for, as long as it is still usable.
async function findAccount(rawToken) {
  let setup;
  try {
    setup = readSetupToken(requireString(rawToken, "token"));
  } catch (err) {
    if (err instanceof HttpError) throw err;
    throw invalidLink();
  }

  const table = TABLES[setup.kind];
  if (!table) throw invalidLink();

  const result = await pool.query(
    `SELECT id, name, email, password_hash FROM ${table} WHERE id = $1`,
    [setup.accountId]
  );
  const account = result.rows[0];
  if (!account || !matchesPassword(setup.fingerprint, account.password_hash)) throw invalidLink();
  return { kind: setup.kind, table, account };
}

export async function getPasswordSetup(req, res) {
  const { kind, account } = await findAccount(req.query.token);
  res.json({ kind, name: account.name, email: account.email });
}

export async function completePasswordSetup(req, res) {
  const password = requirePassword(req.body?.password);
  const { kind, table, account } = await findAccount(req.body?.token);

  // Matching on the old hash makes the link single-use even under concurrent requests.
  // Tenant users also record when they accepted their invitation.
  const accepted = kind === AccountKind.USER ? ", password_set_at = now()" : "";
  const result = await pool.query(
    `UPDATE ${table} SET password_hash = $1${accepted} WHERE id = $2 AND password_hash = $3`,
    [await hashPassword(password), account.id, account.password_hash]
  );
  if (result.rowCount === 0) throw invalidLink();

  res.json({ kind, email: account.email });
}
