-- Licensing: platform owners define plans and assign them to tenants as licenses.
-- Tenant admins see their licenses and can request plans; owners approve requests.

CREATE TABLE IF NOT EXISTS plans (
  id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
  code TEXT UNIQUE NOT NULL,
  name TEXT NOT NULL,
  description TEXT NOT NULL DEFAULT '',
  -- base plans carry the workspace's user seats; add-ons only add capabilities.
  kind TEXT NOT NULL DEFAULT 'base' CHECK (kind IN ('base', 'addon')),
  features TEXT[] NOT NULL DEFAULT '{}',
  default_seats INT CHECK (default_seats IS NULL OR default_seats > 0),
  max_seats INT CHECK (max_seats IS NULL OR max_seats > 0),
  monthly_test_runs INT CHECK (monthly_test_runs IS NULL OR monthly_test_runs > 0),
  -- NULL price = "custom pricing" (contact sales).
  price_cents INT CHECK (price_cents IS NULL OR price_cents >= 0),
  currency TEXT NOT NULL DEFAULT 'USD',
  billing_period TEXT NOT NULL DEFAULT 'monthly' CHECK (billing_period IN ('monthly', 'annual')),
  -- Public plans are offered to tenant admins; private ones are assigned by owners only.
  is_public BOOLEAN NOT NULL DEFAULT TRUE,
  is_popular BOOLEAN NOT NULL DEFAULT FALSE,
  sort_order INT NOT NULL DEFAULT 0,
  archived_at TIMESTAMPTZ,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS tenant_licenses (
  id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
  tenant_id UUID NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
  plan_id UUID NOT NULL REFERENCES plans(id),
  -- User seats; NULL for add-ons.
  seats INT CHECK (seats IS NULL OR seats > 0),
  starts_on DATE NOT NULL DEFAULT current_date,
  -- Last day the license is valid; NULL = no end date.
  ends_on DATE,
  status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'suspended', 'cancelled')),
  notes TEXT NOT NULL DEFAULT '',
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  CHECK (ends_on IS NULL OR ends_on >= starts_on)
);
CREATE INDEX IF NOT EXISTS tenant_licenses_tenant_idx ON tenant_licenses (tenant_id);

CREATE TABLE IF NOT EXISTS license_requests (
  id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
  tenant_id UUID NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
  plan_id UUID NOT NULL REFERENCES plans(id),
  seats INT CHECK (seats IS NULL OR seats > 0),
  message TEXT NOT NULL DEFAULT '',
  status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'approved', 'declined', 'withdrawn')),
  requested_by UUID REFERENCES users(id) ON DELETE SET NULL,
  response_note TEXT NOT NULL DEFAULT '',
  license_id UUID REFERENCES tenant_licenses(id) ON DELETE SET NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  resolved_at TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS license_requests_tenant_idx ON license_requests (tenant_id, created_at DESC);
-- One open request per plan per tenant.
CREATE UNIQUE INDEX IF NOT EXISTS license_requests_one_pending
  ON license_requests (tenant_id, plan_id) WHERE status = 'pending';

-- Audit trail shown to tenant admins as "License history".
CREATE TABLE IF NOT EXISTS license_events (
  id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
  tenant_id UUID NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
  license_id UUID REFERENCES tenant_licenses(id) ON DELETE SET NULL,
  request_id UUID REFERENCES license_requests(id) ON DELETE SET NULL,
  plan_name TEXT NOT NULL,
  action TEXT NOT NULL,
  detail JSONB NOT NULL DEFAULT '{}',
  actor_kind TEXT NOT NULL CHECK (actor_kind IN ('owner', 'user')),
  actor_name TEXT NOT NULL DEFAULT '',
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS license_events_tenant_idx ON license_events (tenant_id, created_at DESC);
