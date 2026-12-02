// Licensing rules shared by the owner console and tenant admin routes.
import { HttpError, badRequest, conflict } from "./httpError.js";

const DATE_PATTERN = /^\d{4}-\d{2}-\d{2}$/;
const UUID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
export const EXPIRING_WITHIN_DAYS = 30;
const MAX_COUNT = 1_000_000;

/**
 * What a license means today. The stored status only says whether an owner
 * suspended or cancelled it; dates decide the rest.
 *   active | expiring (ends within 30 days) | scheduled (not started) | expired | suspended | cancelled
 */
export function effectiveStatusSql(alias = "l") {
  return `CASE
    WHEN ${alias}.status <> 'active' THEN ${alias}.status
    WHEN ${alias}.starts_on > current_date THEN 'scheduled'
    WHEN ${alias}.ends_on IS NOT NULL AND ${alias}.ends_on < current_date THEN 'expired'
    WHEN ${alias}.ends_on IS NOT NULL AND ${alias}.ends_on <= current_date + ${EXPIRING_WITHIN_DAYS} THEN 'expiring'
    ELSE 'active' END`;
}

/** A license grants access when it is active or expiring. */
export function inForceSql(alias = "l") {
  return `(${alias}.status = 'active' AND ${alias}.starts_on <= current_date
           AND (${alias}.ends_on IS NULL OR ${alias}.ends_on >= current_date))`;
}

/**
 * Seats of a tenant. The limit applies once the tenant has ever had a base
 * license; workspaces that were never licensed are not limited. Every account
 * that is not deactivated takes a seat, including pending invitations.
 */
export async function seatSummary(db, tenantId) {
  const result = await db.query(
    `SELECT
       EXISTS (SELECT 1 FROM tenant_licenses l JOIN plans p ON p.id = l.plan_id
               WHERE l.tenant_id = $1 AND p.kind = 'base') AS enforced,
       COALESCE((SELECT SUM(l.seats) FROM tenant_licenses l JOIN plans p ON p.id = l.plan_id
                 WHERE l.tenant_id = $1 AND p.kind = 'base' AND ${inForceSql("l")}), 0)::int AS total,
       (SELECT COUNT(*) FROM users WHERE tenant_id = $1 AND status = 'active')::int AS used`,
    [tenantId]
  );
  const { enforced, total, used } = result.rows[0];
  return {
    enforced,
    total: enforced ? total : null,
    used,
    available: enforced ? Math.max(total - used, 0) : null,
  };
}

/**
 * Throws 409 when adding `extra` active users would exceed the tenant's seats.
 * Call inside a transaction after lockTenant, so concurrent invites cannot both
 * take the last seat.
 */
export async function assertSeatsAvailable(client, tenantId, extra = 1) {
  const seats = await seatSummary(client, tenantId);
  if (seats.enforced && seats.used + extra > seats.total) {
    const error = new HttpError(
      409,
      seats.total === 0
        ? "Your workspace has no license in force. Ask the platform owner to renew it."
        : `All ${seats.total} seats of your license are in use. Request more seats or deactivate a user first.`
    );
    error.publicCode = "SEAT_LIMIT";
    throw error;
  }
}

export async function lockTenant(client, tenantId) {
  await client.query(`SELECT id FROM tenants WHERE id = $1 FOR UPDATE`, [tenantId]);
}

export async function logEvent(db, { tenantId, licenseId = null, requestId = null, planName, action, detail = {}, actor }) {
  await db.query(
    // clock_timestamp(), not now(): several events of one transaction keep their order.
    `INSERT INTO license_events (tenant_id, license_id, request_id, plan_name, action, detail, actor_kind, actor_name, created_at)
     VALUES ($1, $2, $3, $4, $5, $6, $7, $8, clock_timestamp())`,
    [tenantId, licenseId, requestId, planName, action, JSON.stringify(detail), actor.kind, actor.name]
  );
}

// ── Validation ──────────────────────────────────────────────────────────────

export function requireUuid(value, name) {
  if (typeof value !== "string" || !UUID_PATTERN.test(value)) throw badRequest(`${name} must be a valid UUID`);
  return value;
}

export function optionalCount(value, name) {
  if (value === null || value === undefined || value === "") return null;
  const n = Number(value);
  if (!Number.isInteger(n) || n < 1 || n > MAX_COUNT) throw badRequest(`${name} must be a whole number from 1 to ${MAX_COUNT}`);
  return n;
}

export function optionalText(value, name, max) {
  if (value === null || value === undefined) return "";
  if (typeof value !== "string") throw badRequest(`${name} must be text`);
  const text = value.trim();
  if (text.length > max) throw badRequest(`${name} must be at most ${max} characters`);
  return text;
}

/** YYYY-MM-DD that is a real calendar date, or null when empty and allowed. */
export function optionalDate(value, name, { allowNull = true } = {}) {
  if (value === null || value === undefined || value === "") {
    if (allowNull) return null;
    throw badRequest(`${name} is required`);
  }
  if (typeof value !== "string" || !DATE_PATTERN.test(value)) throw badRequest(`${name} must be a date (YYYY-MM-DD)`);
  const date = new Date(`${value}T00:00:00Z`);
  if (Number.isNaN(date.getTime()) || date.toISOString().slice(0, 10) !== value) {
    throw badRequest(`${name} is not a valid date`);
  }
  return value;
}

export const today = () => new Date().toISOString().slice(0, 10);

/**
 * Validates seats for a plan: base plans need seats within the plan's maximum,
 * add-ons have none.
 */
export function seatsForPlan(plan, value) {
  if (plan.kind === "addon") return null;
  const seats = optionalCount(value, "seats") ?? plan.default_seats;
  if (!seats) throw badRequest("seats is required for this plan");
  if (plan.max_seats && seats > plan.max_seats) {
    throw badRequest(`${plan.name} allows at most ${plan.max_seats} seats`);
  }
  return seats;
}

export function assertDateOrder(startsOn, endsOn) {
  if (endsOn && endsOn < startsOn) throw badRequest("The end date must be on or after the start date");
}

export const alreadyPending = () => conflict("There is already a pending request for this plan");
