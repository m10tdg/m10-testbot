import { pool } from "../db.js";
import { sendContactReply } from "../lib/email.js";

const EMAIL_PATTERN = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
const UUID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;

function invalidRequest(message) {
  const error = new Error(message);
  error.status = 400;
  return error;
}

function requireMessageId(value) {
  if (!UUID_PATTERN.test(value)) throw invalidRequest("Invalid message ID");
  return value;
}

function requiredText(value, field, maxLength) {
  if (typeof value !== "string") {
    const error = new Error(`${field} is required`);
    error.status = 400;
    throw error;
  }

  const text = value.trim();
  if (!text || text.length > maxLength) {
    const error = new Error(
      text ? `${field} must be ${maxLength} characters or fewer` : `${field} is required`
    );
    error.status = 400;
    throw error;
  }
  return text;
}

export async function submitContactMessage(req, res) {
  const name = requiredText(req.body?.name, "Name", 120);
  const email = requiredText(req.body?.email, "Email", 254).toLowerCase();
  const subject = requiredText(req.body?.subject, "Subject", 200);
  const message = requiredText(req.body?.message, "Message", 5000);

  if (!EMAIL_PATTERN.test(email)) {
    return res.status(400).json({ error: "Enter a valid email address" });
  }

  const result = await pool.query(
    `INSERT INTO contact_messages (name, email, subject, message)
     VALUES ($1, $2, $3, $4)
     RETURNING id, created_at`,
    [name, email, subject, message]
  );

  res.status(201).json({ message: "Your message has been received", ...result.rows[0] });
}

const DEFAULT_PAGE_SIZE = 10;
const MAX_PAGE_SIZE = 50;

function positiveInt(value, fallback, field, max = Number.MAX_SAFE_INTEGER) {
  if (value === undefined) return fallback;
  const number = Number(value);
  if (!Number.isInteger(number) || number < 1 || number > max) {
    throw invalidRequest(`${field} must be an integer between 1 and ${max}`);
  }
  return number;
}

export async function listContactMessages(req, res) {
  const page = positiveInt(req.query.page, 1, "page");
  const pageSize = positiveInt(req.query.pageSize, DEFAULT_PAGE_SIZE, "pageSize", MAX_PAGE_SIZE);

  const [itemsResult, countResult] = await Promise.all([
    pool.query(
      `SELECT id, name, email, subject, message, created_at, is_read, reply_text, responded_at
       FROM contact_messages
       ORDER BY created_at DESC, id DESC
       LIMIT $1 OFFSET $2`,
      [pageSize, (page - 1) * pageSize]
    ),
    pool.query(
      `SELECT COUNT(*)::int AS total,
              COUNT(*) FILTER (WHERE NOT is_read)::int AS unread
       FROM contact_messages`
    ),
  ]);

  const { total, unread } = countResult.rows[0];
  res.json({ items: itemsResult.rows, page, pageSize, total, unread });
}

export async function updateContactMessageReadStatus(req, res) {
  const id = requireMessageId(req.params.id);
  if (typeof req.body?.isRead !== "boolean") {
    throw invalidRequest("isRead must be a boolean");
  }

  const result = await pool.query(
    `UPDATE contact_messages
     SET is_read = $2
     WHERE id = $1
     RETURNING id, is_read`,
    [id, req.body.isRead]
  );
  if (!result.rows[0]) {
    const error = new Error("Message not found");
    error.status = 404;
    throw error;
  }
  res.json({ message: result.rows[0] });
}

export async function replyToContactMessage(req, res) {
  const id = requireMessageId(req.params.id);
  const reply = requiredText(req.body?.message, "Reply", 5000);
  const found = await pool.query(
    `SELECT name, email, subject
     FROM contact_messages
     WHERE id = $1`,
    [id]
  );
  const contact = found.rows[0];
  if (!contact) {
    const error = new Error("Message not found");
    error.status = 404;
    throw error;
  }

  try {
    await sendContactReply({
      to: contact.email,
      name: contact.name,
      subject: contact.subject,
      message: reply,
    });
  } catch (error) {
    console.error(`[backend-service] could not send contact reply to ${contact.email}:`, error.message);
    const deliveryError = new Error("The reply email could not be sent. Please try again.");
    deliveryError.status = 502;
    throw deliveryError;
  }

  const result = await pool.query(
    `UPDATE contact_messages
     SET reply_text = $2, responded_at = now(), is_read = TRUE
     WHERE id = $1
     RETURNING id, reply_text, responded_at, is_read`,
    [id, reply]
  );
  res.json({ message: result.rows[0] });
}
