import "dotenv/config";

function required(name) {
  const value = process.env[name];
  if (!value) throw new Error(`[auth-service] missing required env var ${name}`);
  return value;
}

export const config = {
  port: Number(process.env.PORT || 4005),
  databaseUrl: required("DATABASE_URL"),
  jwtSecret: required("JWT_SECRET"),
  jwtExpiresIn: process.env.JWT_EXPIRES_IN || "8h",
  corsOrigin: process.env.CORS_ORIGIN || "*",
  // Public URL of the frontend; invitation emails link to its /set-password page.
  appUrl: (process.env.APP_URL || "http://localhost:5173").replace(/\/+$/, ""),
  inviteExpiresIn: process.env.INVITE_EXPIRES_IN || "72h",
  smtp: {
    host: process.env.SMTP_HOST || "localhost",
    port: Number(process.env.SMTP_PORT || 1025),
    secure: process.env.SMTP_SECURE === "true",
    user: process.env.SMTP_USER || "",
    pass: process.env.SMTP_PASSWORD || "",
    from: process.env.MAIL_FROM || "M10 Platform <no-reply@m10.local>",
  },
  // Optional: the first platform owner, created at startup if it does not exist yet.
  initialOwner: process.env.INITIAL_OWNER_EMAIL
    ? {
        email: process.env.INITIAL_OWNER_EMAIL,
        password: process.env.INITIAL_OWNER_PASSWORD,
        name: process.env.INITIAL_OWNER_NAME || "Platform Owner",
      }
    : null,
};
