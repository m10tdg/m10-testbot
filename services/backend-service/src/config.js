import "dotenv/config";

function required(name) {
  const value = process.env[name];
  if (!value) throw new Error(`[backend-service] missing required env var ${name}`);
  return value;
}

export const config = {
  port: Number(process.env.PORT || 4006),
  databaseUrl: required("DATABASE_URL"),
  jwtSecret: required("JWT_SECRET"),
  corsOrigin: process.env.CORS_ORIGIN || "*",
  smtp: {
    host: process.env.SMTP_HOST || "localhost",
    port: Number(process.env.SMTP_PORT || 1025),
    secure: process.env.SMTP_SECURE === "true",
    user: process.env.SMTP_USER || "",
    pass: process.env.SMTP_PASSWORD || "",
    from: process.env.MAIL_FROM || "M10 Platform <no-reply@m10.local>",
  },
};
