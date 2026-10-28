import { randomBytes } from "node:crypto";
import bcrypt from "bcryptjs";

const SALT_ROUNDS = 12;

// Compared against when an email is unknown, so a failed sign-in takes the same
// time whether or not the account exists (prevents email enumeration by timing).
const DUMMY_HASH = bcrypt.hashSync("m10-dummy-password", SALT_ROUNDS);

export function hashPassword(password) {
  return bcrypt.hash(password, SALT_ROUNDS);
}

export function verifyPassword(password, passwordHash) {
  return bcrypt.compare(password, passwordHash ?? DUMMY_HASH);
}

// Placeholder password for invited accounts. It is never shown to anyone: the
// invitee replaces it through the emailed set-password link.
export function generatePassword() {
  return randomBytes(24).toString("base64url");
}
