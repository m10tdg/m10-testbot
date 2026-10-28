// Invitation links: a new tenant admin or platform owner is created with a random
// password and receives an email linking to the frontend's /set-password page.
import { createHash } from "node:crypto";
import nodemailer from "nodemailer";
import { config } from "../config.js";
import { badGateway } from "./httpError.js";
import { Audience, signToken, verifyToken } from "./tokens.js";

export const AccountKind = Object.freeze({
  USER: "user",
  OWNER: "owner",
});

const transport = nodemailer.createTransport({
  host: config.smtp.host,
  port: config.smtp.port,
  secure: config.smtp.secure,
  auth: config.smtp.user ? { user: config.smtp.user, pass: config.smtp.pass } : undefined,
});

// Ties a link to the password it replaces, so it stops working once used.
function passwordFingerprint(passwordHash) {
  return createHash("sha256").update(passwordHash).digest("base64url").slice(0, 16);
}

export function createSetupLink(kind, accountId, passwordHash) {
  const token = signToken(
    Audience.PASSWORD_SETUP,
    accountId,
    { kind, pwd: passwordFingerprint(passwordHash) },
    { expiresIn: config.inviteExpiresIn }
  );
  return `${config.appUrl}/set-password?token=${encodeURIComponent(token)}`;
}

// Returns { kind, accountId, fingerprint }; throws if the token is invalid or expired.
export function readSetupToken(token) {
  const claims = verifyToken(token, Audience.PASSWORD_SETUP);
  return { kind: claims.kind, accountId: claims.sub, fingerprint: claims.pwd };
}

export function matchesPassword(fingerprint, passwordHash) {
  return fingerprint === passwordFingerprint(passwordHash);
}

function escapeHtml(value) {
  return value.replace(/[&<>"']/g, (char) => `&#${char.charCodeAt(0)};`);
}

// Throws a 502 when the email cannot be sent, so callers can roll back.
export async function sendInvite({ to, name, link, intro }) {
  const text = [
    `Hello ${name},`,
    "",
    intro,
    "",
    "Set your password to activate your account:",
    link,
    "",
    `This link expires in ${config.inviteExpiresIn} and can only be used once.`,
  ].join("\n");

  const html = `
    <p>Hello ${escapeHtml(name)},</p>
    <p>${escapeHtml(intro)}</p>
    <p>
      <a href="${escapeHtml(link)}"
         style="display:inline-block;padding:10px 18px;border-radius:8px;background:#4c6ef5;color:#fff;text-decoration:none">
        Set your password
      </a>
    </p>
    <p style="color:#6b7280;font-size:13px">
      This link expires in ${escapeHtml(config.inviteExpiresIn)} and can only be used once.<br>
      If the button does not work, copy this address into your browser:<br>
      ${escapeHtml(link)}
    </p>`;

  try {
    await transport.sendMail({
      from: config.smtp.from,
      to,
      subject: "Your M10 Platform account",
      text,
      html,
    });
  } catch (err) {
    console.error(`[auth-service] could not send invitation to ${to}:`, err.message);
    throw badGateway("The invitation email could not be sent. Please try again.");
  }
}
