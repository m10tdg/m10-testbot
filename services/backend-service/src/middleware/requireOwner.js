import jwt from "jsonwebtoken";
import { config } from "../config.js";

export function requireOwner(req, res, next) {
  const [scheme, token] = (req.headers.authorization || "").split(" ");
  if (scheme !== "Bearer" || !token) {
    return res.status(401).json({ error: "Authentication required" });
  }

  try {
    req.auth = jwt.verify(token, config.jwtSecret, {
      audience: "m10-owner",
      issuer: "m10-auth-service",
    });
    next();
  } catch {
    res.status(401).json({ error: "Session is invalid or has expired" });
  }
}
