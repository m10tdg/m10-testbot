import express from "express";
import { config } from "./config.js";
import { pool } from "./db.js";
import { requireOwner } from "./middleware/requireOwner.js";
import {
  createBlog,
  getPublishedBlog,
  listOwnerBlogs,
  listPublishedBlogs,
  updateBlog,
  updateBlogPublication,
} from "./routes/blogs.js";
import {
  listContactMessages,
  replyToContactMessage,
  submitContactMessage,
  updateContactMessageReadStatus,
} from "./routes/contact.js";

const app = express();
app.use(express.json({ limit: "128kb" }));

app.use((req, res, next) => {
  res.setHeader("Access-Control-Allow-Origin", config.corsOrigin);
  res.setHeader("Access-Control-Allow-Headers", "Content-Type, Authorization");
  res.setHeader("Access-Control-Allow-Methods", "GET, POST, PUT, PATCH, OPTIONS");
  if (req.method === "OPTIONS") return res.sendStatus(204);
  next();
});

function asyncRoute(handler) {
  return (req, res, next) => Promise.resolve(handler(req, res, next)).catch(next);
}

app.get("/health", (req, res) =>
  res.json({ status: "ok", service: "backend-service" })
);
app.post("/contact", asyncRoute(submitContactMessage));
app.get("/blogs", asyncRoute(listPublishedBlogs));
app.get("/blogs/:slug", asyncRoute(getPublishedBlog));
app.get("/owner/blogs", requireOwner, asyncRoute(listOwnerBlogs));
app.post("/owner/blogs", requireOwner, asyncRoute(createBlog));
app.put("/owner/blogs/:id", requireOwner, asyncRoute(updateBlog));
app.patch("/owner/blogs/:id/publish", requireOwner, asyncRoute(updateBlogPublication));
app.get("/owner/messages", requireOwner, asyncRoute(listContactMessages));
app.patch("/owner/messages/:id/read", requireOwner, asyncRoute(updateContactMessageReadStatus));
app.post("/owner/messages/:id/reply", requireOwner, asyncRoute(replyToContactMessage));

app.use((err, req, res, next) => {
  if (res.headersSent) return next(err);
  const statusCode = Number.isInteger(err.statusCode) ? err.statusCode : err.status || 500;
  if (statusCode >= 500) {
    console.error("[backend-service] request failed:", err);
  }
  res.status(statusCode).json({
    error: statusCode >= 500 ? "Request failed" : err.message,
  });
});

const server = app.listen(config.port, () => {
  console.log(`[backend-service] listening on http://localhost:${config.port}`);
});

async function shutdown() {
  server.close(async () => {
    await pool.end();
    process.exit(0);
  });
}

process.on("SIGTERM", shutdown);
process.on("SIGINT", shutdown);
