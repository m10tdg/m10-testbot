// License overview for tenant admins, and plan requests sent to the platform owners.
import { pool, withTransaction } from "../db.js";
import { HttpError, badRequest, conflict } from "../lib/httpError.js";
import {
  alreadyPending,
  effectiveStatusSql,
  logEvent,
  optionalCount,
  optionalText,
  requireUuid,
  seatSummary,
} from "../lib/licensing.js";
import { REQUEST_SELECT, toPlan, toRequest } from "./licensingOwner.js";

const UNIQUE_VIOLATION = "23505";
const HISTORY_LIMIT = 100;

export async function getLicenseOverview(req, res) {
  const tenantId = req.admin.tenant_id;
  const [licenses, seats, plans, requests, history] = await Promise.all([
    pool.query(
      `SELECT l.id, l.plan_id, l.seats, to_char(l.starts_on, 'YYYY-MM-DD') AS starts_on,
              to_char(l.ends_on, 'YYYY-MM-DD') AS ends_on, l.status, ${effectiveStatusSql("l")} AS effective_status,
              l.created_at,
              p.name, p.code, p.description, p.kind, p.features, p.monthly_test_runs, p.max_seats,
              p.price_cents, p.currency, p.billing_period
       FROM tenant_licenses l JOIN plans p ON p.id = l.plan_id
       WHERE l.tenant_id = $1
       ORDER BY l.status = 'cancelled', p.kind, l.created_at DESC`,
      [tenantId]
    ),
    seatSummary(pool, tenantId),
    pool.query(
      `SELECT * FROM plans WHERE is_public AND archived_at IS NULL ORDER BY sort_order, created_at`
    ),
    pool.query(`${REQUEST_SELECT} WHERE r.tenant_id = $1 ORDER BY r.created_at DESC LIMIT 50`, [tenantId]),
    pool.query(
      `SELECT id, license_id, plan_name, action, detail, actor_kind, actor_name, created_at
       FROM license_events WHERE tenant_id = $1 ORDER BY created_at DESC LIMIT ${HISTORY_LIMIT}`,
      [tenantId]
    ),
  ]);

  res.json({
    seats,
    licenses: licenses.rows.map((r) => ({
      id: r.id,
      planId: r.plan_id,
      seats: r.seats,
      startsOn: r.starts_on,
      endsOn: r.ends_on,
      status: r.status,
      effectiveStatus: r.effective_status,
      createdAt: r.created_at,
      plan: {
        name: r.name,
        code: r.code,
        description: r.description,
        kind: r.kind,
        features: r.features,
        monthlyTestRuns: r.monthly_test_runs,
        maxSeats: r.max_seats,
        priceCents: r.price_cents,
        currency: r.currency,
        billingPeriod: r.billing_period,
      },
    })),
    // Owner-only fields (sort order, visibility) are not needed by tenants.
    plans: plans.rows.map((row) => {
      const { sortOrder: _sortOrder, isPublic: _isPublic, archived: _archived, ...plan } = toPlan(row);
      return plan;
    }),
    requests: requests.rows.map(toRequest),
    history: history.rows.map((r) => ({
      id: r.id,
      licenseId: r.license_id,
      planName: r.plan_name,
      action: r.action,
      detail: r.detail,
      actorKind: r.actor_kind,
      actorName: r.actor_name,
      createdAt: r.created_at,
    })),
  });
}

export async function createLicenseRequest(req, res) {
  const body = req.body ?? {};
  const planId = requireUuid(body.planId, "planId");
  const message = optionalText(body.message, "message", 1000);
  const tenantId = req.admin.tenant_id;

  const planResult = await pool.query(`SELECT * FROM plans WHERE id = $1 AND is_public AND archived_at IS NULL`, [planId]);
  const plan = planResult.rows[0];
  if (!plan) throw new HttpError(404, "Plan not found");

  let seats = null;
  if (plan.kind === "base") {
    seats = optionalCount(body.seats, "seats") ?? plan.default_seats;
    if (!seats) throw badRequest("seats is required for this plan");
    if (plan.max_seats && seats > plan.max_seats) throw badRequest(`${plan.name} allows at most ${plan.max_seats} seats`);
  }

  try {
    const request = await withTransaction(async (client) => {
      const inserted = await client.query(
        `INSERT INTO license_requests (tenant_id, plan_id, seats, message, requested_by)
         VALUES ($1, $2, $3, $4, $5) RETURNING id`,
        [tenantId, planId, seats, message, req.admin.id]
      );
      const requestId = inserted.rows[0].id;
      await logEvent(client, {
        tenantId,
        requestId,
        planName: plan.name,
        action: "requested",
        detail: { seats, message },
        actor: { kind: "user", name: req.admin.name },
      });
      const result = await client.query(`${REQUEST_SELECT} WHERE r.id = $1`, [requestId]);
      return result.rows[0];
    });
    res.status(201).json({ request: toRequest(request) });
  } catch (err) {
    if (err.code === UNIQUE_VIOLATION) throw alreadyPending();
    throw err;
  }
}

export async function withdrawLicenseRequest(req, res) {
  const requestId = requireUuid(req.params.requestId, "request id");
  await withTransaction(async (client) => {
    const result = await client.query(
      `${REQUEST_SELECT} WHERE r.id = $1 AND r.tenant_id = $2 FOR UPDATE OF r`,
      [requestId, req.admin.tenant_id]
    );
    const request = result.rows[0];
    if (!request) throw new HttpError(404, "Request not found");
    if (request.status !== "pending") throw conflict(`This request was already ${request.status}`);
    await client.query(`UPDATE license_requests SET status = 'withdrawn', resolved_at = now() WHERE id = $1`, [requestId]);
    await logEvent(client, {
      tenantId: req.admin.tenant_id,
      requestId,
      planName: request.plan_name,
      action: "request_withdrawn",
      actor: { kind: "user", name: req.admin.name },
    });
  });
  res.json({ ok: true });
}

// Public price list for the marketing /pricing page: no sign-in, only the plans an
// owner marked as offered (public) and not archived, without internal fields.
export async function listPublicPlans(req, res) {
  const result = await pool.query(
    `SELECT * FROM plans WHERE is_public AND archived_at IS NULL ORDER BY sort_order, created_at`
  );
  res.setHeader("Cache-Control", "public, max-age=60");
  res.json({
    items: result.rows.map((row) => {
      const plan = toPlan(row);
      return {
        id: plan.id,
        name: plan.name,
        description: plan.description,
        kind: plan.kind,
        features: plan.features,
        maxSeats: plan.maxSeats,
        monthlyTestRuns: plan.monthlyTestRuns,
        priceCents: plan.priceCents,
        currency: plan.currency,
        billingPeriod: plan.billingPeriod,
        isPopular: plan.isPopular,
      };
    }),
  });
}
