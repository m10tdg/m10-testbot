-- Tenant user management: admins can deactivate accounts, and see who has
-- accepted their invitation and when each user last signed in.
ALTER TABLE users
  ADD COLUMN IF NOT EXISTS status TEXT NOT NULL DEFAULT 'active',
  ADD COLUMN IF NOT EXISTS last_login_at TIMESTAMPTZ,
  ADD COLUMN IF NOT EXISTS invited_by UUID REFERENCES users(id) ON DELETE SET NULL;

DO $$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'users_status_check') THEN
    ALTER TABLE users ADD CONSTRAINT users_status_check CHECK (status IN ('active', 'inactive'));
  END IF;

  -- NULL means "invited, has not set a password yet". Accounts that existed before
  -- this column are treated as set up; the backfill runs only when it is added.
  IF NOT EXISTS (
    SELECT 1 FROM information_schema.columns
    WHERE table_name = 'users' AND column_name = 'password_set_at'
  ) THEN
    ALTER TABLE users ADD COLUMN password_set_at TIMESTAMPTZ;
    UPDATE users SET password_set_at = COALESCE(created_at, now());
  END IF;
END $$;
