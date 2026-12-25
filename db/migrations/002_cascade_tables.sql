-- 002: tables for the extraction cascade (docs/DESIGN.md, section 7).
-- Applied once by scripts/migrate.py inside one transaction: all of it or none of it.
-- Plain CREATE (no IF NOT EXISTS) on purpose: if a table already exists, something is
-- out of step and we want the migration to fail loudly rather than skip silently.


-- documents: one row per scanned image that goes through the cascade.
-- WHY: attempts and gold values both hang off "this one scan", so the scan needs its own id.
CREATE TABLE documents (
    -- WHY bigserial: an auto-incrementing 64-bit id; documents grow without bound
    -- and int (2.1 billion) is a limit not worth worrying about later.
    id              bigserial   PRIMARY KEY,

    -- WHY NULL: a new scan has no template until stage A matches one (or a person confirms).
    -- WHY ON DELETE RESTRICT: deleting a template must not silently orphan or erase the
    -- documents read with it; the delete is refused until those documents are dealt with.
    template_id     uuid        NULL REFERENCES form_templates(id) ON DELETE RESTRICT,

    -- WHY UNIQUE: one row per stored image. Re-running the cascade on the same image adds
    -- attempts to the same document instead of creating a duplicate document.
    image_path      text        NOT NULL UNIQUE,

    -- WHY CHECK: a status outside this list is a bug; the database refuses it,
    -- so a typo like 'Done' can never hide a document from "WHERE status = 'done'".
    status          text        NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending', 'needs_review', 'done', 'failed')),

    -- WHY: pgvector distance to the matched template (smaller = more alike). Kept so we can
    -- tune the "is this the same form?" cut-off later. Distances are never negative.
    match_distance  real        NULL CHECK (match_distance >= 0),

    -- WHY: where the document came from when it is benchmark data (e.g. 'funsd');
    -- NULL for real scans, so eval queries can filter benchmark rows in or out.
    dataset         text        NULL,

    -- WHY: keep the dataset's own train/test split. Calibrating on test forms and then
    -- reporting accuracy on the same forms would overstate how good the cascade is.
    split           text        NULL CHECK (split IN ('train', 'test')),

    created_at      timestamptz NOT NULL DEFAULT now(),

    -- WHY: a split only means something inside a dataset.
    CONSTRAINT documents_split_needs_dataset CHECK (split IS NULL OR dataset IS NOT NULL)
);


-- extraction_attempts: the audit trail. One row per stage per field, append-only.
-- WHY: answers "why does this record say X?", and lets us recompute metrics for a new
-- threshold or calibration offline without calling any model again.
CREATE TABLE extraction_attempts (
    id           bigserial    PRIMARY KEY,

    -- WHY ON DELETE CASCADE: attempts mean nothing without their document; deleting a
    -- document (for example a bad upload) removes its attempts with it.
    document_id  bigint       NOT NULL REFERENCES documents(id) ON DELETE CASCADE,

    -- WHY CHECK <> '': an empty field name would be an unjoinable, unreadable row.
    field_name   text         NOT NULL CHECK (field_name <> ''),

    -- WHY CHECK: only these stages write attempts (preprocess and template memory don't
    -- read values). Matches the stage names in app/cascade/cascade.yaml.
    stage        text         NOT NULL CHECK (stage IN ('ocr', 'vision', 'human')),

    -- WHY NULL: a failed read (rate limit, bad JSON, unreadable) is still recorded.
    value        text         NULL,

    -- WHY CHECK 0..1: confidences are probabilities; anything else is a bug upstream.
    -- (real also allows 'NaN'; NaN BETWEEN 0 AND 1 is false in Postgres, so it is refused too.)
    confidence   real         NOT NULL CHECK (confidence BETWEEN 0 AND 1),

    -- WHY a stored flag: the routing decision made at the time, under the threshold in force
    -- then. Recomputing it from today's cascade.yaml would rewrite history.
    accepted     boolean      NOT NULL DEFAULT false,

    -- WHY numeric(10,4): money must add up exactly; real/float would drift when summed.
    -- WHY CHECK >= 0: a negative cost would quietly make a stage look cheaper than it is.
    cost_inr     numeric(10,4) NOT NULL DEFAULT 0 CHECK (cost_inr >= 0),

    -- WHY NOT NULL: every attempt must say what produced it ('tesseract-5', 'openai/gpt-4o',
    -- 'human'), or stage-vs-model comparisons are impossible.
    model        text         NOT NULL,

    error        text         NULL,       -- e.g. 'rate_limited', 'bad_json'
    raw          jsonb        NULL,       -- the stage's raw response, kept for debugging
    created_at   timestamptz  NOT NULL DEFAULT now(),

    -- WHY: same rule as FieldResult.is_resolved(): you cannot accept nothing, or an error.
    CONSTRAINT attempts_accepted_has_value
        CHECK (NOT accepted OR (value IS NOT NULL AND error IS NULL))
);


-- gold_values: the answer key. What each field on a document really says.
-- WHY a separate table: truth is written once by a person or a dataset, never by the cascade,
-- so it can't be overwritten by an attempt and every accuracy query is a simple join.
CREATE TABLE gold_values (
    -- WHY ON DELETE CASCADE: an answer key for a deleted document is useless.
    document_id     bigint NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    field_name      text   NOT NULL CHECK (field_name <> ''),
    expected_value  text   NOT NULL,

    -- WHY: exactly one true answer per field per document. This is the requested
    -- UNIQUE (document_id, field_name), made the primary key: a primary key is
    -- UNIQUE + NOT NULL, and this pair is what identifies a gold row.
    PRIMARY KEY (document_id, field_name)
);


-- Indexes.
-- WHY index foreign keys: Postgres does not do it automatically. Without one, every
-- "attempts for document 42" query and every DELETE on the parent table scans the whole child.
CREATE INDEX documents_template_idx ON documents (template_id);

-- WHY three columns: leftmost column covers the document_id foreign key, and the full
-- (document, field, newest first) order is exactly what the final_fields view sorts by.
CREATE INDEX extraction_attempts_doc_field_idx
    ON extraction_attempts (document_id, field_name, created_at DESC);

-- WHY: "how did OCR do this week?" filters by stage and time range.
CREATE INDEX extraction_attempts_stage_created_idx ON extraction_attempts (stage, created_at);

-- gold_values.document_id needs no extra index: it is the first column of the primary key,
-- and that index already serves lookups and cascaded deletes by document_id.


-- final_fields: the value we currently believe for each field of each document.
-- WHY a view: one definition of "final" that every query and report shares, instead of
-- the same DISTINCT ON copied (and drifting) across the codebase. It stores nothing.
CREATE VIEW final_fields AS
SELECT DISTINCT ON (a.document_id, a.field_name)
       a.document_id,
       a.field_name,
       a.value,
       a.stage,
       a.confidence,
       a.model,
       a.id          AS attempt_id,
       a.created_at
FROM extraction_attempts a
WHERE a.accepted
ORDER BY a.document_id, a.field_name, a.created_at DESC, a.id DESC;   -- id breaks same-time ties


-- WHY: the analyst agent's read-only role (created in 001) can read the new data too.
GRANT SELECT ON documents, extraction_attempts, gold_values, final_fields TO formlens_readonly;
