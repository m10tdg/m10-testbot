// Owner console: define plans, assign them to tenants as licenses, and answer
// the plan requests tenant admins send.
import { pool, withTransaction } from "../db.js";
import { HttpError, badRequest, conflict } from "../lib/httpError.js";
import {
  assertDateOrder,
  effectiveStatusSql,
  logEvent,
  optionalCount,
  optionalDate,
  optionalText,
  requireUuid,
  seatSummary,
  seatsForPlan,
  today,
} from "../lib/licensing.js";
import { requireSlug, requireString } from "../lib/validation.js";

const UNIQUE_VIOLATION = "23505";
const KINDS = ["base", "addon"];
const PERIODS = ["monthly", "annual"];
const LICENSE_STATUSES = ["active", "suspended", "cancelled"];
const MAX_FEATURES = 30;

const notFound = (what) => new HttpError(404, `${what} not found`);

// ── Plans ───────────────────────────────────────────────────────────────────

const PLAN_FIELDS = `p.id, p.code, p.name, p.description, p.kind, p.features, p.default_seats, p.max_seats,
  p.monthly_test_runs, p.price_cents, p.currency, p.billing_period, p.is_public, p.is_popular,
  p.sort_order, p.archived_at, p.created_at, p.updated_at`;

export function toPlan(row) {
  return {
    id: row.id,
    code: row.code,
    name: row.name,
    description: row.description,
    kind: row.kind,
    features: row.features,
    defaultSeats: row.default_seats,
    maxSeats: row.max_seats,
    monthlyTestRuns: row.monthly_test_runs,
    priceCents: row.price_cents,
    currency: row.currency,
    billingPeriod: row.billing_period,
    isPublic: row.is_public,
    isPopular: row.is_popular,
    sortOrder: row.sort_order,
    archived: row.archived_at !== null,
    createdAt: row.created_at,
    updatedAt: row.updated_at,
    ...(row.license_count !== undefined && { activeLicenses: row.license_count }),
  };
}

function slugify(name) {
  return name
    .toLowerCase()
    .normalize("NFKD")
    .replace(/[̀-ͯ]/g, "")
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 60);
}

function features(value) {
  if (value === undefined || value === null) return [];
  if (!Array.isArray(value)) throw badRequest("features must be a list");
  const items = value.map((f) => optionalText(f, "feature", 200)).filter(Boolean);
  if (items.length > MAX_FEATURES) throw badRequest(`A plan can list at most ${MAX_FEATURES} features`);
  return items;
}

function bool(value, name) {
  if (typeof value !== "boolean") throw badRequest(`${name} must be true or false`);
  return value;
}

/** Reads plan fields from a request body; `partial` for PATCH. */
function planInput(body, partial) {
  const out = {};
  const has = (key) => body[key] !== undefined;

  if (!partial || has("name")) {
    out.name = requireString(body.name, "name");
    if (out.name.length > 120) throw badRequest("name must be at most 120 characters");
  }
  if (has("code") && body.code !== "") out.code = requireSlug(body.code, "code");
  else if (!partial) out.code = requireSlug(slugify(out.name) || "plan", "code");
  if (!partial || has("description")) out.description = optionalText(body.description, "description", 1000);
  if (!partial || has("kind")) {
    out.kind = body.kind ?? "base";
    if (!KINDS.includes(out.kind)) throw badRequest(`kind must be one of: ${KINDS.join(", ")}`);
  }
  if (!partial || has("features")) out.features = features(body.features);
  if (!partial || has("defaultSeats")) out.default_seats = optionalCount(body.defaultSeats, "defaultSeats");
  if (!partial || has("maxSeats")) out.max_seats = optionalCount(body.maxSeats, "maxSeats");
  if (!partial || has("monthlyTestRuns")) out.monthly_test_runs = optionalCount(body.monthlyTestRuns, "monthlyTestRuns");
  if (!partial || has("priceCents")) {
    const price = body.priceCents;
    if (price === null || price === undefined || price === "") out.price_cents = null;
    else if (!Number.isInteger(price) || price < 0 || price > 1_000_000_000) {
      throw badRequest("priceCents must be a whole number of cents, or null for custom pricing");
    } else out.price_cents = price;
  }
  if (!partial || has("currency")) {
    out.currency = typeof body.currency === "string" && body.currency ? body.currency.toUpperCase() : "USD";
    if (!/^[A-Z]{3}$/.test(out.currency)) throw badRequest("currency must be a 3-letter code such as USD");
  }
  if (!partial || has("billingPeriod")) {
    out.billing_period = body.billingPeriod ?? "monthly";
    if (!PERIODS.includes(out.billing_period)) throw badRequest(`billingPeriod must be one of: ${PERIODS.join(", ")}`);
  }
  if (!partial || has("isPublic")) out.is_public = body.isPublic === undefined ? true : bool(body.isPublic, "isPublic");
  if (!partial || has("isPopular")) out.is_popular = body.isPopular === undefined ? false : bool(body.isPopular, "isPopular");
  if (!partial || has("sortOrder")) {
    const order = body.sortOrder ?? 0;
    if (!Number.isInteger(order) || Math.abs(order) > 10_000) throw badRequest("sortOrder must be a whole number");
    out.sort_order = order;
  }
  if (partial && has("archived")) out.archived_at = bool(body.archived, "archived") ? "now" : null;
  return out;
}

function assertSeatRange(plan) {
  if (plan.kind === "addon") return;
  if (plan.default_seats && plan.max_seats && plan.default_seats > plan.max_seats) {
    throw badRequest("Default seats cannot be more than the maximum seats");
  }
}

export async function listPlans(req, res) {
  const result = await pool.query(
    `SELECT ${PLAN_FIELDS},
       (SELECT COUNT(*)::int FROM tenant_licenses l WHERE l.plan_id = p.id AND l.status <> 'cancelled') AS license_count
     FROM plans p
     ORDER BY p.archived_at IS NOT NULL, p.sort_order, p.created_at`
  );
  res.json({ items: result.rows.map(toPlan) });
}

export async function createPlan(req, res) {
  const plan = planInput(req.body ?? {}, false);
  assertSeatRange(plan);
  try {
    const result = await pool.query(
      `INSERT INTO plans (code, name, description, kind, features, default_seats, max_seats, monthly_test_runs,
                          price_cents, currency, billing_period, is_public, is_popular, sort_order)
       VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14)
       RETURNING ${PLAN_FIELDS.replace(/p\./g, "")}`,
      [plan.code, plan.name, plan.description, plan.kind, plan.features, plan.default_seats, plan.max_seats,
        plan.monthly_test_runs, plan.price_cents, plan.currency, plan.billing_period, plan.is_public,
        plan.is_popular, plan.sort_order]
    );
    res.status(201).json({ plan: toPlan({ ...result.rows[0], license_count: 0 }) });
  } catch (err) {
    if (err.code === UNIQUE_VIOLATION) throw conflict("A plan with this code already exists");
    throw err;
  }
}

export async function updatePlan(req, res) {
  const planId = requireUuid(req.params.planId, "plan id");
  const changes = planInput(req.body ?? {}, true);
  if (Object.keys(changes).length === 0) throw badRequest("Nothing to update");

  try {
    const plan = await withTransaction(async (client) => {
      const current = await client.query(`SELECT ${PLAN_FIELDS.replace(/p\./g, "")} FROM plans WHERE id = $1 FOR UPDATE`, [planId]);
      if (!current.rows[0]) throw notFound("Plan");
      const merged = { ...current.rows[0], ...changes };
      assertSeatRange(merged);
      if (changes.kind && changes.kind !== current.rows[0].kind) {
        const used = await client.query(`SELECT 1 FROM tenant_licenses WHERE plan_id = $1 LIMIT 1`, [planId]);
        if (used.rows[0]) throw conflict("This plan is already licensed to tenants, so its kind cannot change");
      }

      // Column names come from planInput's fixed keys, never from the request.
      const values = [planId];
      const sets = [];
      for (const [column, value] of Object.entries(changes)) {
        if (column === "archived_at" && value === "now") {
          sets.push("archived_at = COALESCE(archived_at, now())");
        } else {
          values.push(value);
          sets.push(`${column} = $${values.length}`);
        }
      }
      const result = await client.query(
        `UPDATE plans SET ${sets.join(", ")}, updated_at = now() WHERE id = $1
         RETURNING ${PLAN_FIELDS.replace(/p\./g, "")},
           (SELECT COUNT(*)::int FROM tenant_licenses l WHERE l.plan_id = plans.id AND l.status <> 'cancelled') AS license_count`,
        values
      );
      return result.rows[0];
    });
    res.json({ plan: toPlan(plan) });
  } catch (err) {
    if (err.code === UNIQUE_VIOLATION) throw conflict("A plan with this code already exists");
    throw err;
  }
}

// Only plans that were never licensed or requested can be deleted; others are archived.
export async function deletePlan(req, res) {
  const planId = requireUuid(req.params.planId, "plan id");
  const used = await pool.query(
    `SELECT EXISTS (SELECT 1 FROM tenant_licenses WHERE plan_id = $1)
         OR EXISTS (SELECT 1 FROM license_requests WHERE plan_id = $1) AS used`,
    [planId]
  );
  if (used.rows[0].used) throw conflict("This plan has been used by tenants. Archive it instead.");
  const result = await pool.query(`DELETE FROM plans WHERE id = $1`, [planId]);
  if (result.rowCount === 0) throw notFound("Plan");
  res.status(204).end();
}

// ── Licenses ────────────────────────────────────────────────────────────────

const LICENSE_SELECT = `
  SELECT l.id, l.tenant_id, t.name AS tenant_name, l.plan_id, p.name AS plan_name, p.kind AS plan_kind,
         p.max_seats AS plan_max_seats, l.seats, to_char(l.starts_on, 'YYYY-MM-DD') AS starts_on,
         to_char(l.ends_on, 'YYYY-MM-DD') AS ends_on, l.status, ${effectiveStatusSql("l")} AS effective_status,
         l.notes, l.created_at, l.updated_at
  FROM tenant_licenses l
  JOIN tenants t ON t.id = l.tenant_id
  JOIN plans p ON p.id = l.plan_id`;

export function toLicense(row) {
  return {
    id: row.id,
    tenantId: row.tenant_id,
    tenantName: row.tenant_name,
    planId: row.plan_id,
    planName: row.plan_name,
    planKind: row.plan_kind,
    planMaxSeats: row.plan_max_seats,
    seats: row.seats,
    startsOn: row.starts_on,
    endsOn: row.ends_on,
    status: row.status,
    effectiveStatus: row.effective_status,
    notes: row.notes,
    createdAt: row.created_at,
    updatedAt: row.updated_at,
  };
}

async function ownerActor(req) {
  const result = await pool.query(`SELECT name FROM platform_owners WHERE id = $1`, [req.auth.sub]);
  return { kind: "owner", name: result.rows[0]?.name ?? "Platform owner" };
}

async function loadLicense(db, id, { lock = false } = {}) {
  const result = await db.query(`${LICENSE_SELECT} WHERE l.id = $1 ${lock ? "FOR UPDATE OF l" : ""}`, [id]);
  if (!result.rows[0]) throw notFound("License");
  return result.rows[0];
}

export async function listLicenses(req, res) {
  const values = [];
  let filter = "";
  if (req.query.tenantId) {
    values.push(requireUuid(req.query.tenantId, "tenantId"));
    filter = `WHERE l.tenant_id = $1`;
  }
  const [licenses, seats] = await Promise.all([
    pool.query(`${LICENSE_SELECT} ${filter} ORDER BY t.name, l.status <> 'active', l.created_at DESC`, values),
    pool.query(
      `SELECT tenant_id, COUNT(*) FILTER (WHERE status = 'active')::int AS used FROM users GROUP BY tenant_id`
    ),
  ]);
  const used = new Map(seats.rows.map((r) => [r.tenant_id, r.used]));
  res.json({ items: licenses.rows.map((r) => ({ ...toLicense(r), tenantSeatsUsed: used.get(r.tenant_id) ?? 0 })) });
}

/** Creates a license in an open transaction; used by "assign" and "approve request". */
async function insertLicense(client, { tenantId, planId, seats, startsOn, endsOn, notes, actor, requestId = null }) {
  const tenant = await client.query(`SELECT id FROM tenants WHERE id = $1`, [tenantId]);
  if (!tenant.rows[0]) throw notFound("Tenant");
  const planResult = await client.query(`SELECT * FROM plans WHERE id = $1`, [planId]);
  const plan = planResult.rows[0];
  if (!plan) throw notFound("Plan");
  if (plan.archived_at) throw badRequest("This plan is archived and cannot be assigned");

  const seatCount = seatsForPlan(plan, seats);
  const start = startsOn ?? today();
  assertDateOrder(start, endsOn);

  const result = await client.query(
    `INSERT INTO tenant_licenses (tenant_id, plan_id, seats, starts_on, ends_on, notes)
     VALUES ($1, $2, $3, $4, $5, $6) RETURNING id`,
    [tenantId, planId, seatCount, start, endsOn, notes]
  );
  const licenseId = result.rows[0].id;
  await logEvent(client, {
    tenantId,
    licenseId,
    requestId,
    planName: plan.name,
    action: "assigned",
    detail: { seats: seatCount, startsOn: start, endsOn },
    actor,
  });
  return licenseId;
}

function licenseBody(body) {
  return {
    seats: body.seats,
    startsOn: optionalDate(body.startsOn, "startsOn"),
    endsOn: optionalDate(body.endsOn, "endsOn"),
    notes: optionalText(body.notes, "notes", 1000),
  };
}

export async function createLicense(req, res) {
  const body = req.body ?? {};
  const tenantId = requireUuid(body.tenantId, "tenantId");
  const planId = requireUuid(body.planId, "planId");
  const actor = await ownerActor(req);
  const license = await withTransaction(async (client) => {
    const id = await insertLicense(client, { tenantId, planId, ...licenseBody(body), actor });
    return loadLicense(client, id);
  });
  res.status(201).json({ license: toLicense(license) });
}

export async function updateLicense(req, res) {
  const licenseId = requireUuid(req.params.licenseId, "license id");
  const body = req.body ?? {};
  const actor = await ownerActor(req);

  const license = await withTransaction(async (client) => {
    const current = await loadLicense(client, licenseId, { lock: true });
    if (current.status === "cancelled") throw conflict("Cancelled licenses cannot be changed. Assign a new one.");

    const next = {
      seats: current.seats,
      starts_on: current.starts_on,
      ends_on: current.ends_on,
      status: current.status,
      notes: current.notes,
    };
    if (body.seats !== undefined) {
      next.seats = seatsForPlan(
        { kind: current.plan_kind, max_seats: current.plan_max_seats, name: current.plan_name, default_seats: null },
        body.seats
      );
    }
    if (body.startsOn !== undefined) next.starts_on = optionalDate(body.startsOn, "startsOn", { allowNull: false });
    if (body.endsOn !== undefined) next.ends_on = optionalDate(body.endsOn, "endsOn");
    if (body.notes !== undefined) next.notes = optionalText(body.notes, "notes", 1000);
    if (body.status !== undefined) {
      if (!LICENSE_STATUSES.includes(body.status)) throw badRequest(`status must be one of: ${LICENSE_STATUSES.join(", ")}`);
      next.status = body.status;
    }
    assertDateOrder(next.starts_on, next.ends_on);

    await client.query(
      `UPDATE tenant_licenses SET seats = $1, starts_on = $2, ends_on = $3, status = $4, notes = $5, updated_at = now()
       WHERE id = $6`,
      [next.seats, next.starts_on, next.ends_on, next.status, next.notes, licenseId]
    );

    // One history entry per meaningful change, so tenants can follow what happened.
    const event = (action, detail) =>
      logEvent(client, { tenantId: current.tenant_id, licenseId, planName: current.plan_name, action, detail, actor });
    if (next.status !== current.status) {
      await event(
        next.status === "cancelled" ? "cancelled" : next.status === "suspended" ? "suspended" : "reactivated",
        {}
      );
    }
    if (next.seats !== current.seats) await event("seats_changed", { from: current.seats, to: next.seats });
    if (next.ends_on !== current.ends_on) {
      const extended = next.ends_on === null || (current.ends_on !== null && next.ends_on > current.ends_on);
      await event(extended ? "renewed" : "end_date_changed", { from: current.ends_on, to: next.ends_on });
    }
    if (next.starts_on !== current.starts_on) {
      await event("start_date_changed", { from: current.starts_on, to: next.starts_on });
    }
    return loadLicense(client, licenseId);
  });
  res.json({ license: toLicense(license) });
}

// ── Requests from tenant admins ─────────────────────────────────────────────

export const REQUEST_SELECT = `
  SELECT r.id, r.tenant_id, t.name AS tenant_name, r.plan_id, p.name AS plan_name, p.kind AS plan_kind,
         r.seats, r.message, r.status, r.response_note, r.license_id, r.created_at, r.resolved_at,
         u.name AS requested_by_name, u.email AS requested_by_email
  FROM license_requests r
  JOIN tenants t ON t.id = r.tenant_id
  JOIN plans p ON p.id = r.plan_id
  LEFT JOIN users u ON u.id = r.requested_by`;

export function toRequest(row) {
  return {
    id: row.id,
    tenantId: row.tenant_id,
    tenantName: row.tenant_name,
    planId: row.plan_id,
    planName: row.plan_name,
    planKind: row.plan_kind,
    seats: row.seats,
    message: row.message,
    status: row.status,
    responseNote: row.response_note,
    licenseId: row.license_id,
    createdAt: row.created_at,
    resolvedAt: row.resolved_at,
    requestedBy: row.requested_by_name ? { name: row.requested_by_name, email: row.requested_by_email } : null,
  };
}

export async function listRequests(req, res) {
  const status = req.query.status;
  if (status !== undefined && !["pending", "approved", "declined", "withdrawn"].includes(status)) {
    throw badRequest("status must be pending, approved, declined or withdrawn");
  }
  const result = await pool.query(
    `${REQUEST_SELECT} ${status ? "WHERE r.status = $1" : ""}
     ORDER BY r.status <> 'pending', r.created_at DESC LIMIT 200`,
    status ? [status] : []
  );
  const items = result.rows.map(toRequest);
  // Seats in use per tenant help the owner decide how many seats to grant.
  const seats = await Promise.all(
    [...new Set(items.filter((r) => r.status === "pending").map((r) => r.tenantId))].map(async (id) => [
      id,
      await seatSummary(pool, id),
    ])
  );
  const byTenant = new Map(seats);
  res.json({ items: items.map((r) => ({ ...r, tenantSeats: byTenant.get(r.tenantId) ?? null })) });
}

async function lockPendingRequest(client, requestId) {
  const result = await client.query(`${REQUEST_SELECT} WHERE r.id = $1 FOR UPDATE OF r`, [requestId]);
  const request = result.rows[0];
  if (!request) throw notFound("Request");
  if (request.status !== "pending") throw conflict(`This request was already ${request.status}`);
  return request;
}

export async function approveRequest(req, res) {
  const requestId = requireUuid(req.params.requestId, "request id");
  const body = req.body ?? {};
  const actor = await ownerActor(req);

  const result = await withTransaction(async (client) => {
    const request = await lockPendingRequest(client, requestId);
    const note = optionalText(body.note, "note", 1000);
    const licenseId = await insertLicense(client, {
      tenantId: request.tenant_id,
      planId: request.plan_id,
      ...licenseBody({ ...body, seats: body.seats ?? request.seats }),
      actor,
      requestId,
    });
    await client.query(
      `UPDATE license_requests SET status = 'approved', resolved_at = now(), response_note = $1, license_id = $2
       WHERE id = $3`,
      [note, licenseId, requestId]
    );
    await logEvent(client, {
      tenantId: request.tenant_id,
      licenseId,
      requestId,
      planName: request.plan_name,
      action: "request_approved",
      detail: { note },
      actor,
    });
    return { license: toLicense(await loadLicense(client, licenseId)) };
  });
  res.json(result);
}

export async function declineRequest(req, res) {
  const requestId = requireUuid(req.params.requestId, "request id");
  const note = optionalText(req.body?.note, "note", 1000);
  const actor = await ownerActor(req);

  await withTransaction(async (client) => {
    const request = await lockPendingRequest(client, requestId);
    await client.query(
      `UPDATE license_requests SET status = 'declined', resolved_at = now(), response_note = $1 WHERE id = $2`,
      [note, requestId]
    );
    await logEvent(client, {
      tenantId: request.tenant_id,
      requestId,
      planName: request.plan_name,
      action: "request_declined",
      detail: { note },
      actor,
    });
  });
  res.json({ ok: true });
}
