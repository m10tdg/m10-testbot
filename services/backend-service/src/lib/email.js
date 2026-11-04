import nodemailer from "nodemailer";
import { config } from "../config.js";

const transport = nodemailer.createTransport({
  host: config.smtp.host,
  port: config.smtp.port,
  secure: config.smtp.secure,
  auth: config.smtp.user ? { user: config.smtp.user, pass: config.smtp.pass } : undefined,
});

export async function sendContactReply({ to, name, subject, message }) {
  await transport.sendMail({
    from: config.smtp.from,
    to,
    subject: `Re: ${subject}`,
    text: [`Hello ${name},`, "", message].join("\n"),
    html: `<p>Hello ${escapeHtml(name)},</p><p>${escapeHtml(message).replace(/\n/g, "<br>")}</p>`,
  });
}

function escapeHtml(value) {
  return value.replace(/[&<>"']/g, (char) => `&#${char.charCodeAt(0)};`);
}
