-- 001: the original FormLens schema (milestone 1). Applied by scripts/migrate.py.
-- Every statement is idempotent, so it is safe on a database created before migrations existed.

CREATE EXTENSION IF NOT EXISTS vector;

-- A template is the metadata describing one form layout.
-- Editing a confirmed template later creates version + 1, so old
-- submissions stay tied to the version they were collected under.
CREATE TABLE IF NOT EXISTS form_templates (
    id               uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    name             text        NOT NULL,
    version          integer     NOT NULL DEFAULT 1,
    status           text        NOT NULL DEFAULT 'draft'
                     CHECK (status IN ('draft', 'confirmed', 'rejected', 'superseded')),
    fields           jsonb       NOT NULL,           -- list of field definitions
    source_image     text,                           -- path of the original photo
    image_embedding  vector(512),                    -- used later for template matching
    created_at       timestamptz NOT NULL DEFAULT now(),
    confirmed_at     timestamptz,
    UNIQUE (name, version)
);

-- Entered data. Answers are JSONB keyed by field name, so a new form
-- needs no migration.
CREATE TABLE IF NOT EXISTS submissions (
    id           bigserial PRIMARY KEY,
    template_id  uuid        NOT NULL REFERENCES form_templates(id),
    answers      jsonb       NOT NULL,
    source       text        NOT NULL DEFAULT 'api'
                 CHECK (source IN ('api', 'scan', 'voice')),
    created_at   timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS submissions_template_idx ON submissions (template_id);
CREATE INDEX IF NOT EXISTS submissions_answers_gin ON submissions USING gin (answers);

-- Every human decision on a proposed schema. This becomes an MLflow
-- metric later: "percent of schemas accepted without edits".
CREATE TABLE IF NOT EXISTS review_events (
    id           bigserial PRIMARY KEY,
    template_id  uuid        NOT NULL REFERENCES form_templates(id),
    action       text        NOT NULL CHECK (action IN ('correct', 'edited', 'rejected')),
    proposed     jsonb       NOT NULL,   -- what the model suggested
    final        jsonb,                  -- what the user confirmed (null if rejected)
    created_at   timestamptz NOT NULL DEFAULT now()
);

-- Read-only role for the analyst agent (stage 5). It can only SELECT.
DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'formlens_readonly') THEN
        CREATE ROLE formlens_readonly NOLOGIN;
    END IF;
END $$;
GRANT SELECT ON form_templates, submissions TO formlens_readonly;
