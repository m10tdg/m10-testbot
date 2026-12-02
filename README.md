# TESTBOT — Local Development

You will end up with **4 terminal windows open** (one per running service) plus
the one you're typing setup commands into.

---

## Prerequisites (check these first)

Open a terminal and run each of these. If any fail, install that tool before continuing.

```bash
docker --version        # need Docker installed and running
node --version           # need v20 or newer
python3 --version        # need 3.12 or newer (3.10+ probably works too)
```

You also need an **OpenAI API key** (the agents call `openai.com`'s API to generate
test scripts and analyze results). Get one at platform.openai.com if you don't have
one — you'll paste it into a `.env` file in Step 6.

---

## Step 1 — Start the infrastructure (Kafka, Postgres, Qdrant, fake S3)

```bash
cd testbot/infra
docker compose up -d
```

The `backend-service` for the public Contact and Blog pages is included in this Compose
stack and is available at `http://localhost:4006`. It stores contact messages and blog
posts in PostgreSQL. The public blog API exposes only published posts; platform owners
can create, edit, publish, and unpublish posts using owner-authenticated endpoints.
The owner console also exposes an authenticated inbox at `GET /owner/messages`
(paginated with `?page=` and `?pageSize=`, default 10, max 50),
read-status updates, and email replies. Replies use the same `SMTP_*` and
`MAIL_FROM` settings as `auth-service`; locally they are available in Mailpit at
`http://localhost:8025`.

Wait about 20 seconds, then check everything is actually running:

```bash
docker compose ps
```

**You should see:** 6 containers, all with status `Up` — `postgres`, `zookeeper`,
`kafka`, `kafka-ui`, `qdrant`, `localstack`.

If any container is missing or restarting, run `docker compose logs <name>` to see why
before continuing.

---

## Step 2 — Verify the database schema loaded

```bash
docker exec -it infra-postgres-1 psql -U testbot -d testbot -c "\dt"
```

**You should see:** a list of tables — `tenants`, `projects`, `documents`, `test_runs`, `reports`.

Now check the seeded demo tenant exists:

```bash
docker exec -it infra-postgres-1 psql -U testbot -d testbot -c "SELECT id, name FROM tenants;"
```

**You should see:** one row — `Demo Company`, with id `11111111-1111-1111-1111-111111111111`.

Write that ID down (or just remember it's `1111...1111`) — you'll use it as `tenantId`
in every request from here on, since we haven't built login/auth yet.

**If step 2 doesn't show these tables:** the schema didn't auto-load. Tear down and
recreate the Postgres volume: `docker compose down -v && docker compose up -d`, then
repeat Step 2. (The `-v` wipes the database — that's fine, nothing important is in it yet.)

---

## Step 3 — Create the S3 buckets (fake S3, via Localstack)

```bash
cd testbot/infra
bash create-buckets.sh
```

**You should see:** two lines of (mostly empty) output with no errors.

Verify:

```bash
curl http://localhost:4566/m10-documents
curl http://localhost:4566/m10-artifacts
```

**You should see:** XML output starting with `<ListBucketResult>` for both — meaning the
bucket exists and is empty. If you see an error instead, re-run Step 3.

---

## Step 4 — Run Project Service, create your first real project

Open a **new terminal window** (keep it open — this service needs to keep running).

```bash
cd testbot/services/project-service
npm install
cp .env.example .env
npm start
```

**You should see:** `[project-service] listening on http://localhost:4001`

Leave that terminal running. In your **original terminal**, create a project:

```bash
curl -X POST http://localhost:4001/projects \
  -H "Content-Type: application/json" \
  -d '{"tenantId":"11111111-1111-1111-1111-111111111111","name":"Demo Project","slug":"demo-project"}'
```

**You should see:** a JSON response like:
```json
{"projectId":"a1b2c3d4-...","qdrantCollection":"11111111-1111-1111-1111-111111111111_a1b2c3d4-..."}
```

**Copy that `projectId` somewhere** — you'll need it in every step below. From here on,
this guide calls it `<PROJECT_ID>`.

Verify the Qdrant collection was really created:

```bash
curl http://localhost:6333/collections
```

**You should see:** your new collection name listed under `"collections"`.

This proves the full chain worked: HTTP request → Express route → Postgres insert →
Qdrant collection creation.

---

## Step 5 — Run Document Service, upload a document, watch it queue for embedding

New terminal window:

```bash
cd testbot/services/document-service
npm install
cp .env.example .env
npm start
```

**You should see:** `[document-service] listening on http://localhost:4002`

Create a tiny test document on your machine:

```bash
cd testbot
echo "Users can log in with their email and password.

Users can reset their password via a 'Forgot password' link on the login page.

After 3 failed login attempts, the account is locked for 15 minutes." > requirements.txt
```

Upload it (replace `<PROJECT_ID>` with the value from Step 4):

```bash
curl -X POST http://localhost:4002/documents/upload \
  -F "tenantId=11111111-1111-1111-1111-111111111111" \
  -F "projectId=<PROJECT_ID>" \
  -F "docType=requirement" \
  -F "file=@requirements.txt"
```

**You should see:** `{"documentId":"...","s3Path":"...","status":"uploaded"}`

**Check the document-service terminal** — you should NOT see any errors there. The
upload succeeded, the file is in fake S3, and a `document.uploaded` Kafka event was
published. Nothing has consumed it yet — that's the next step.

You can also watch the event land in Kafka visually: open **http://localhost:8085**
(Kafka UI) in your browser → Topics → `document.uploaded` → you should see 1 message.

---

## Step 6 — Run Embedding Service, watch it turn the document into vectors

```bash
cd testbot/services/embedding-service
python3 -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

Now **edit `.env`** and paste your real OpenAI key into `OPENAI_API_KEY=`.

```bash
python main.py
```

**You should see immediately** (it processes the message that's been waiting since Step 5):
```
[embedding-service] waiting for document.uploaded events...
[embedding-service] processing document ... -> collection ...
[embedding-service] split into 1 chunk(s)
[embedding-service] wrote 1 vector(s) into '...'
```

Leave this terminal running — it keeps listening for more uploads.

Verify the vector really landed in Qdrant:

```bash
curl http://localhost:6333/collections/<QDRANT_COLLECTION>/points/count \
  -H "Content-Type: application/json" -d '{}'
```

(use the `qdrantCollection` value from Step 4's response)

**You should see:** `{"result":{"count":1},"status":"ok","time":...}`

This proves the full RAG ingestion chain works: upload → S3 → Kafka → chunk → embed →
Qdrant. This is what your AI agents will search when generating tests.

---

## Step 7 — Run the AI Agent Orchestrator (this is the part you most wanted to build)

```bash
cd testbot/agents/orchestrator
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
playwright install chromium
cp .env.example .env
```

Edit `.env` — paste your OpenAI key again, and make sure `DATABASE_URL` matches
Step 2's Postgres (`postgres://testbot:testbot@localhost:5432/testbot` — already
correct by default).

```bash
python main.py
```

**You should see:** `[orchestrator] waiting for test.requested events...`

Leave this running. This one process contains all five agents (scenario, execution,
visual analysis, analysis, reporting) as nodes in one LangGraph graph — nothing
happens until a `test.requested` event arrives, which is what the next step creates.

---

## Step 8 — Run CI Integration Service, trigger a real test run

```bash
cd testbot/services/ci-integration-service
npm install
cp .env.example .env
npm start
```

**You should see:** `[ci-integration-service] listening on http://localhost:4003`

Now, in your original terminal, trigger a run (replace `<PROJECT_ID>`):

```bash
curl -X POST http://localhost:4003/runs \
  -H "Content-Type: application/json" \
  -d '{
    "tenantId":"11111111-1111-1111-1111-111111111111",
    "projectId":"<PROJECT_ID>",
    "url":"https://example.com",
    "prompt":"Validate the homepage loads and shows a heading",
    "runSource":"ui"
  }'
```

**You should see:** `{"runId":"...","status":"queued"}`

You can optionally attach a per-run visual baseline. Send the same fields as
multipart form data and use the file field name `baseline` (PNG or JPEG, up to
10 MB). The supplied image is compared with the screenshot captured during
this run and does not replace the reusable project baseline:

```bash
curl -X POST http://localhost:4003/runs \
  -F "tenantId=11111111-1111-1111-1111-111111111111" \
  -F "projectId=<PROJECT_ID>" \
  -F "url=https://example.com" \
  -F "prompt=Validate the homepage loads and shows a heading" \
  -F "runSource=ui" \
  -F "baseline=@./homepage-baseline.png"
```

The original JSON request remains supported when no baseline is needed. If the
database was created before baseline uploads were added, apply
the `db-migrate` service adds the nullable `test_runs.baseline_s3_path` column
automatically on the next `docker compose up`.

**Copy that `runId`.**

---

## Step 9 — Watch the whole AI pipeline run, end to end

Switch to your **orchestrator terminal** (Step 7). Within a few seconds you should see:

```
=== starting run <runId> ===
[scenario-agent] generating script for run ...
[scenario-agent] generated N line(s) of test code
[execution-agent] running generated script for run ...
[execution-agent] done. passed=True, consoleErrors=0
[visual-analysis-agent] comparing screenshots for run ...
[visual-analysis-agent] no baseline found, saving this screenshot as the new baseline
[analysis-agent] analyzing results for run ...
[analysis-agent] severity=info
[reporting-agent] building report for run ...
[reporting-agent] report written to ...
=== run <runId> finished: completed ===
```

**This is the moment you're building toward** — an AI agent read your prompt, wrote
real Playwright test code, ran it against a real website in a real browser, took a
screenshot, and wrote a report, entirely on its own.

Now check the status via the API (replace `<runId>`):

```bash
curl http://localhost:4003/runs/<runId>
```

**You should see:** `"status":"completed"` and a `report` object with an `s3_path`.

To view the actual report HTML:

```bash
curl http://localhost:4566/m10-artifacts/11111111-1111-1111-1111-111111111111/<PROJECT_ID>/<runId>/report.html
```

That's raw HTML — paste it into a `.html` file and open it in a browser to see it rendered.

---

## Dashboard API

The dashboard service runs alongside the other services on port `4004`. It reads
the existing Postgres tables and provides tenant-scoped project, run, report,
document, and artifact data; no database migration is needed.

```bash
cd testbot/services/dashboard-service
npm install
JWT_SECRET=<same value as auth-service> npm start
```

Every endpoint except `/health` requires a signed-in tenant user: send the token
from `POST /auth/login` (auth-service) as `Authorization: Bearer <token>`. The
workspace is taken from that token, so users only ever see their own tenant's data.
A `tenantId` query parameter is still accepted for older clients, but a value that
doesn't match the token is rejected with `403`.

```bash
TOKEN=$(curl -s -X POST http://localhost:4005/auth/login \
  -H "Content-Type: application/json" \
  -d '{"email":"<EMAIL>","password":"<PASSWORD>"}' | jq -r .token)
AUTH="Authorization: Bearer $TOKEN"

# Dashboard counts and each project's document/run totals and latest run
curl -H "$AUTH" "http://localhost:4004/dashboard"

# Project metadata and counts
curl -H "$AUTH" "http://localhost:4004/projects/<PROJECT_ID>"

# Documents, test runs (optionally filter by status), and reports
curl -H "$AUTH" "http://localhost:4004/projects/<PROJECT_ID>/documents"
curl -H "$AUTH" "http://localhost:4004/projects/<PROJECT_ID>/runs?status=completed"
curl -H "$AUTH" "http://localhost:4004/reports?projectId=<PROJECT_ID>"

# A run's report metadata and downloadable run artifacts (report, screenshots, DOM)
curl -H "$AUTH" "http://localhost:4004/runs/<RUN_ID>"
curl -H "$AUTH" "http://localhost:4004/runs/<RUN_ID>/artifacts"
```

List endpoints accept `limit` (1–100, default 25) and `offset` (default 0).
Document, report, and artifact responses include S3 download URLs that expire
after 15 minutes. `S3_PUBLIC_ENDPOINT` controls the endpoint embedded in these
URLs; set it to a host accessible to the browser when running outside the local
Compose setup. Browser access is enabled by default; set `CORS_ORIGIN` to the
dashboard's exact origin when deploying. As with the other services, `tenantId`
is currently caller-supplied until authentication and tenant resolution are
implemented; do not expose this API publicly without that protection.
---

## Auth Service (owner panel + tenant sign-in)

The auth service runs on port `4005`. It handles two kinds of accounts:

- **Platform owners** sign in at `/owner/login` in the frontend and register tenants,
  each with its first admin.
- **Tenant users** (starting with that admin) sign in at the regular `/login` page and
  get access to the dashboard.

Nothing needs to be run by hand: on every `docker compose up`, the one-shot
`db-migrate` container applies `infra/migrations/*.sql` (in name order) before any
service starts, and auth-service creates the first platform owner from these
`infra/.env` variables if it does not exist yet:

```bash
INITIAL_OWNER_EMAIL=owner@m10.dev
INITIAL_OWNER_PASSWORD=<choose-a-strong-password>
INITIAL_OWNER_NAME=Platform Owner
JWT_SECRET=<long-random-value>
```

The owner is never overwritten on restart. To change an owner's password, or to add
more owners, run `npm run create-owner -- <email> <password> "<name>"` inside
`services/auth-service` (it needs `DATABASE_URL` pointing at Postgres).

New schema changes go in a new numbered file in `infra/migrations/` and must be
idempotent (`IF NOT EXISTS`, etc.), since every migration re-runs on each `up`.

**You should see:** `[auth-service] listening on http://localhost:4005`

| Method | Path              | Auth         | Purpose                                  |
| ------ | ----------------- | ------------ | ---------------------------------------- |
| POST   | `/owner/login`    | none         | Owner sign-in, returns a JWT              |
| GET    | `/owner/me`       | owner token  | Current owner                            |
| GET    | `/owner/tenants`  | owner token  | List tenants with admin email/user count |
| POST   | `/owner/tenants`  | owner token  | Create a tenant and its first admin      |
| POST   | `/auth/login`     | none         | Tenant user sign-in, returns a JWT       |
| GET    | `/auth/me`        | tenant token | Current user and tenant                  |
| GET    | `/auth/users`     | tenant token | Names and roles of the workspace members |
| GET    | `/auth/admin/users` | tenant admin | List users with status and last sign-in |
| POST   | `/auth/admin/users` | tenant admin | Invite a user (`name`, `email`, `role`); emails a set-password link |
| PATCH  | `/auth/admin/users/:id` | tenant admin | Change `name`, `role` or `status` (`active`/`inactive`) |
| DELETE | `/auth/admin/users/:id` | tenant admin | Remove a user                     |
| POST   | `/auth/admin/users/:id/invite` | tenant admin | Email a new set-password link (resend invite / password reset) |

| GET    | `/auth/admin/license` | tenant admin | Licenses, seat usage, offered plans, requests and license history |
| POST   | `/auth/admin/license/requests` | tenant admin | Request a plan (`planId`, `seats`, `message`) |
| POST   | `/auth/admin/license/requests/:id/withdraw` | tenant admin | Withdraw a pending request |
| GET    | `/public/plans` | none | Offered (public, not archived) plans for the marketing `/pricing` page |
| GET/POST | `/owner/plans` | owner token | List / create plans |
| PATCH/DELETE | `/owner/plans/:id` | owner token | Edit or archive (`archived: true`) a plan; delete only if never used |
| GET/POST | `/owner/licenses` | owner token | List / assign licenses (`tenantId`, `planId`, `seats`, `startsOn`, `endsOn`) |
| PATCH  | `/owner/licenses/:id` | owner token | Change seats or dates, `status`: `active`/`suspended`/`cancelled` |
| GET    | `/owner/license-requests` | owner token | Plan requests from tenant admins |
| POST   | `/owner/license-requests/:id/approve` \| `/decline` | owner token | Answer a request (approving assigns the license) |

**Licensing.** Owners define plans (base plans carry user seats, add-ons do not) and
assign them to tenants. Once a tenant has had a base license, every account that is
not deactivated (including pending invitations) takes a seat, and inviting or
reactivating users fails with `409 {code: "SEAT_LIMIT"}` when the licenses in force
have no seat left. Workspaces that were never licensed are not limited. Monthly test
run limits are shown to tenants but not enforced yet.

Admin routes re-check the caller in the database, so a demoted or deactivated admin
loses access immediately. Admins cannot change their own role or status, and a
workspace always keeps at least one active admin. Deactivated users cannot sign in.
Invitations are sent through the SMTP settings in `infra/.env` (Mailpit at
http://localhost:8025 when none are set); if the email fails, the user is not created.

Owner and tenant tokens use different JWT audiences, so a tenant token is rejected
on owner routes. The other services do not verify these tokens yet and still take
`tenantId` from the request.
