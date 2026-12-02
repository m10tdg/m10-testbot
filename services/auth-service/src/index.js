import express from "express";
import { config } from "./config.js";
import { pool } from "./db.js";
import { saveOwner } from "./lib/owners.js";
import { Audience } from "./lib/tokens.js";
import { requireAuth } from "./middleware/requireAuth.js";
import { getCurrentUser, listTenantUsers, login } from "./routes/auth.js";
import {
  createOwner,
  createTenant,
  getCurrentOwner,
  listOwners,
  listTenants,
  ownerLogin,
} from "./routes/owner.js";
import { completePasswordSetup, getPasswordSetup } from "./routes/passwordSetup.js";
import {
  createUser,
  deleteUser,
  listUsers,
  requireTenantAdmin,
  resendInvite,
  updateUser,
} from "./routes/users.js";
import {
  approveRequest,
  createLicense,
  createPlan,
  declineRequest,
  deletePlan,
  listLicenses,
  listPlans,
  listRequests,
  updateLicense,
  updatePlan,
} from "./routes/licensingOwner.js";
import {
  createLicenseRequest,
  getLicenseOverview,
  listPublicPlans,
  withdrawLicenseRequest,
} from "./routes/licensingTenant.js";

const app = express();
app.use(express.json());

app.use((req, res, next) => {
  res.setHeader("Access-Control-Allow-Origin", config.corsOrigin);
  res.setHeader("Access-Control-Allow-Headers", "Content-Type, Authorization");
  res.setHeader("Access-Control-Allow-Methods", "GET, POST, PATCH, DELETE, OPTIONS");
  if (req.method === "OPTIONS") return res.sendStatus(204);
  next();
});

function asyncRoute(handler) {
  return (req, res, next) => Promise.resolve(handler(req, res, next)).catch(next);
}

const requireOwner = requireAuth(Audience.OWNER);
const requireTenantUser = requireAuth(Audience.TENANT);

app.get("/health", (req, res) => res.json({ status: "ok", service: "auth-service" }));

// Public price list (marketing /pricing page)
app.get("/public/plans", asyncRoute(listPublicPlans));

// Tenant users
app.post("/auth/login", asyncRoute(login));
app.get("/auth/me", requireTenantUser, asyncRoute(getCurrentUser));
app.get("/auth/users", requireTenantUser, asyncRoute(listTenantUsers));

// User management (workspace admins only)
const requireAdmin = [requireTenantUser, requireTenantAdmin];
app.get("/auth/admin/users", requireAdmin, asyncRoute(listUsers));
app.post("/auth/admin/users", requireAdmin, asyncRoute(createUser));
app.patch("/auth/admin/users/:userId", requireAdmin, asyncRoute(updateUser));
app.delete("/auth/admin/users/:userId", requireAdmin, asyncRoute(deleteUser));
app.post("/auth/admin/users/:userId/invite", requireAdmin, asyncRoute(resendInvite));

// Licensing (workspace admins)
app.get("/auth/admin/license", requireAdmin, asyncRoute(getLicenseOverview));
app.post("/auth/admin/license/requests", requireAdmin, asyncRoute(createLicenseRequest));
app.post("/auth/admin/license/requests/:requestId/withdraw", requireAdmin, asyncRoute(withdrawLicenseRequest));

// Invitation links (tenant users and owners)
app.get("/auth/password-setup", asyncRoute(getPasswordSetup));
app.post("/auth/password-setup", asyncRoute(completePasswordSetup));

// Platform owners
app.post("/owner/login", asyncRoute(ownerLogin));
app.get("/owner/me", requireOwner, asyncRoute(getCurrentOwner));
app.get("/owner/tenants", requireOwner, asyncRoute(listTenants));
app.post("/owner/tenants", requireOwner, asyncRoute(createTenant));
app.get("/owner/owners", requireOwner, asyncRoute(listOwners));
app.post("/owner/owners", requireOwner, asyncRoute(createOwner));

// Licensing: plans, tenant licenses and plan requests
app.get("/owner/plans", requireOwner, asyncRoute(listPlans));
app.post("/owner/plans", requireOwner, asyncRoute(createPlan));
app.patch("/owner/plans/:planId", requireOwner, asyncRoute(updatePlan));
app.delete("/owner/plans/:planId", requireOwner, asyncRoute(deletePlan));
app.get("/owner/licenses", requireOwner, asyncRoute(listLicenses));
app.post("/owner/licenses", requireOwner, asyncRoute(createLicense));
app.patch("/owner/licenses/:licenseId", requireOwner, asyncRoute(updateLicense));
app.get("/owner/license-requests", requireOwner, asyncRoute(listRequests));
app.post("/owner/license-requests/:requestId/approve", requireOwner, asyncRoute(approveRequest));
app.post("/owner/license-requests/:requestId/decline", requireOwner, asyncRoute(declineRequest));

app.use((err, req, res, next) => {
  if (res.headersSent) return next(err);
  // express.json() reports malformed bodies with a 4xx `status`.
  const statusCode = Number.isInteger(err.statusCode) ? err.statusCode : err.status || 500;
  if (statusCode >= 500) {
    console.error("[auth-service] request failed:", err);
  }
  res.status(statusCode).json({
    error: statusCode >= 500 ? "Request failed" : err.message,
    // Stable codes the frontend can branch on (e.g. SEAT_LIMIT).
    ...(statusCode < 500 && err.publicCode ? { code: err.publicCode } : {}),
  });
});

async function ensureInitialOwner() {
  if (!config.initialOwner) return;
  const created = await saveOwner(config.initialOwner);
  if (created) console.log(`[auth-service] created initial platform owner ${created.email}`);
}

await ensureInitialOwner();

const server = app.listen(config.port, () => {
  console.log(`[auth-service] listening on http://localhost:${config.port}`);
});

async function shutdown() {
  server.close(async () => {
    await pool.end();
    process.exit(0);
  });
}

process.on("SIGTERM", shutdown);
process.on("SIGINT", shutdown);
