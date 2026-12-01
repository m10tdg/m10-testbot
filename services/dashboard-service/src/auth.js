import jwt from "jsonwebtoken";

// Tenant sessions are issued by auth-service with this audience and issuer
// (see auth-service/src/lib/tokens.js). Owner and password-setup tokens use
// other audiences, so they are rejected here.
const AUDIENCE = "m10-tenant";
const ISSUER = "m10-auth-service";

const secret = process.env.JWT_SECRET;
if (!secret) {
  throw new Error("JWT_SECRET is required (use the same secret as auth-service)");
}

function httpError(statusCode, message) {
  const error = new Error(message);
  error.statusCode = statusCode;
  return error;
}

// Rejects requests without a valid tenant session. On success the caller's
// workspace is available as `req.tenantId`; routes must use it instead of
// anything the client sends.
export function requireTenantUser(req, res, next) {
  const [scheme, token] = (req.headers.authorization || "").split(" ");
  if (scheme !== "Bearer" || !token) {
    return next(httpError(401, "Authentication required"));
  }

  let claims;
  try {
    claims = jwt.verify(token, secret, {
      audience: AUDIENCE,
      issuer: ISSUER,
      algorithms: ["HS256"],
    });
  } catch {
    return next(httpError(401, "Session is invalid or has expired"));
  }
  if (typeof claims.tenantId !== "string") {
    return next(httpError(401, "Session is invalid or has expired"));
  }

  // Older clients still send ?tenantId=. Accept it only when it matches the session.
  if (req.query.tenantId !== undefined && req.query.tenantId !== claims.tenantId) {
    return next(httpError(403, "You do not have access to this workspace"));
  }

  req.tenantId = claims.tenantId;
  req.auth = claims;
  next();
}
