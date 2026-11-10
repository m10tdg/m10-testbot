import { pool } from "../db.js";

const UUID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;

function invalidRequest(message) {
  const error = new Error(message);
  error.status = 400;
  return error;
}

function requiredText(value, field, maxLength) {
  if (typeof value !== "string") throw invalidRequest(`${field} is required`);
  const text = value.trim();
  if (!text) throw invalidRequest(`${field} is required`);
  if (text.length > maxLength) {
    throw invalidRequest(`${field} must be ${maxLength} characters or fewer`);
  }
  return text;
}

function blogId(value) {
  if (!UUID_PATTERN.test(value)) throw invalidRequest("Invalid blog post ID");
  return value;
}

function slugFromTitle(title) {
  const slug = title
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-|-$/g, "")
    .slice(0, 180)
    .replace(/-+$/g, "");
  return slug || "blog-post";
}

function validatePost(body) {
  return {
    title: requiredText(body?.title, "Title", 200),
    excerpt: requiredText(body?.excerpt, "Excerpt", 500),
    content: requiredText(body?.content, "Content", 50000),
  };
}

export async function listPublishedBlogs(req, res) {
  const result = await pool.query(
    `SELECT id, title, slug, excerpt, published_at, created_at
     FROM blog_posts
     WHERE status = 'published'
     ORDER BY published_at DESC`
  );
  res.json({ items: result.rows });
}

export async function getPublishedBlog(req, res) {
  const result = await pool.query(
    `SELECT id, title, slug, excerpt, content, published_at, created_at
     FROM blog_posts
     WHERE slug = $1 AND status = 'published'`,
    [req.params.slug]
  );
  if (!result.rows[0]) {
    const error = new Error("Blog post not found");
    error.status = 404;
    throw error;
  }
  res.json({ post: result.rows[0] });
}

export async function listOwnerBlogs(req, res) {
  const result = await pool.query(
    `SELECT id, title, slug, excerpt, content, status, published_at, created_at, updated_at
     FROM blog_posts
     ORDER BY updated_at DESC`
  );
  res.json({ items: result.rows });
}

export async function createBlog(req, res) {
  const post = validatePost(req.body);
  const status = req.body?.status;
  if (status !== "draft" && status !== "published") {
    throw invalidRequest("Status must be draft or published");
  }

  const baseSlug = slugFromTitle(post.title);
  for (let suffix = 1; suffix <= 100; suffix += 1) {
    const slug = suffix === 1
      ? baseSlug
      : `${baseSlug.slice(0, 180 - String(suffix).length - 1).replace(/-+$/g, "")}-${suffix}`;
    const result = await pool.query(
      `INSERT INTO blog_posts (title, slug, excerpt, content, status, published_at)
       VALUES ($1, $2, $3, $4, $5, CASE WHEN $5 = 'published' THEN now() END)
       ON CONFLICT (slug) DO NOTHING
       RETURNING id, title, slug, excerpt, content, status, published_at, created_at, updated_at`,
      [post.title, slug, post.excerpt, post.content, status]
    );
    if (result.rows[0]) return res.status(201).json({ post: result.rows[0] });
  }
  const error = new Error("Could not generate a unique blog post URL");
  error.status = 409;
  throw error;
}

export async function updateBlog(req, res) {
  const id = blogId(req.params.id);
  const post = validatePost(req.body);
  const result = await pool.query(
    `UPDATE blog_posts
     SET title = $2, excerpt = $3, content = $4, updated_at = now()
     WHERE id = $1
     RETURNING id, title, slug, excerpt, content, status, published_at, created_at, updated_at`,
    [id, post.title, post.excerpt, post.content]
  );
  if (!result.rows[0]) {
    const error = new Error("Blog post not found");
    error.status = 404;
    throw error;
  }
  res.json({ post: result.rows[0] });
}

export async function updateBlogPublication(req, res) {
  const id = blogId(req.params.id);
  if (typeof req.body?.published !== "boolean") {
    throw invalidRequest("published must be a boolean");
  }
  const result = await pool.query(
    `UPDATE blog_posts
     SET status = CASE WHEN $2 THEN 'published' ELSE 'draft' END,
         published_at = CASE WHEN $2 THEN COALESCE(published_at, now()) ELSE NULL END,
         updated_at = now()
     WHERE id = $1
     RETURNING id, title, slug, excerpt, content, status, published_at, created_at, updated_at`,
    [id, req.body.published]
  );
  if (!result.rows[0]) {
    const error = new Error("Blog post not found");
    error.status = 404;
    throw error;
  }
  res.json({ post: result.rows[0] });
}
