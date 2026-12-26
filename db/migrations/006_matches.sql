-- 006: matches between purchases and quality_alerts, their append-only audit trail, and the
-- matcher's runs. Design: docs/matching.md.
--
-- WHY a match is only ever a candidate: a batch number on a bill can be misread, and two makers
-- can use the same batch number (243 batch numbers on the lists are shared by different
-- products). The matcher proposes; a person confirms or rejects. Nothing confirms itself.

CREATE TABLE matches (
    id            bigserial   PRIMARY KEY,
    -- WHY ON DELETE RESTRICT (the default) on both: a match that a person has looked at is
    -- evidence; its purchase or alert must not disappear from under it.
    purchase_id   bigint      NOT NULL REFERENCES purchases (id),
    alert_id      bigint      NOT NULL REFERENCES quality_alerts (id),
    -- WHY three tiers, not one score cut: they mean different things to a reviewer.
    --   strong   = batch identical and product similar
    --   possible = batch one cheap OCR edit away and product similar, or batch identical and
    --              product unclear (e.g. brand on the bill, generic on the list)
    --   weak     = batch identical but product clearly different (probably another maker's batch)
    tier          text        NOT NULL CHECK (tier IN ('strong', 'possible', 'weak')),
    -- WHY a score as well: ordering inside a tier (review queue), not a decision.
    score         numeric(5,4) NOT NULL CHECK (score >= 0 AND score <= 1),
    -- WHY jsonb reasons: what agreed and what did not, and by how much (batch method and distance,
    -- product similarity, expiry agreement), so the reviewer sees why it was proposed.
    reasons       jsonb       NOT NULL CHECK (jsonb_typeof(reasons) = 'object'),
    -- WHY status is a column here AND an event in match_events: the column is what the queue reads;
    -- the events are the record of who changed it, when and why. The API changes both in one transaction.
    status        text        NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'confirmed', 'rejected')),
    -- WHY run_id: which matcher run (and so which thresholds) proposed it.
    run_id        bigint,
    created_at    timestamptz NOT NULL DEFAULT now(),
    -- WHY unique: re-running the matcher (or both directions finding the same pair) must not
    -- propose the same pair twice. Inserts use ON CONFLICT DO NOTHING, so a decision is never reset.
    CONSTRAINT matches_pair UNIQUE (purchase_id, alert_id)
);
-- WHY: the review queue reads pending matches, strongest first.
CREATE INDEX matches_status_tier ON matches (status, tier, score DESC);
CREATE INDEX matches_alert ON matches (alert_id);

-- Audit trail. WHY append-only (21 CFR Part 11 11.10(e), as a design reference, not a claim):
-- computer-generated, time-stamped, records who did what and why, and a change never obscures
-- what was recorded before. Corrections are new events, never edits.
CREATE TABLE match_events (
    id                 bigserial   PRIMARY KEY,
    match_id           bigint      NOT NULL REFERENCES matches (id),
    -- WHY free-text actor with a CHECK: there is no login yet (localhost only); the API requires a
    -- name, and the matcher writes "matcher:run <id>".
    actor              text        NOT NULL CHECK (btrim(actor) <> ''),
    action             text        NOT NULL CHECK (action IN ('proposed', 'confirmed', 'rejected', 'reopened')),
    -- WHY a reason is required for a person's decision: a rejection without a reason cannot be reviewed.
    reason             text,
    -- WHY a snapshot: the purchase and alert rows as they were when the decision was made, plus the
    -- stored (redacted) page path. Later edits to either row must not change what the person saw.
    evidence_snapshot  jsonb       NOT NULL CHECK (jsonb_typeof(evidence_snapshot) = 'object'),
    at                 timestamptz NOT NULL DEFAULT clock_timestamp(),
    CONSTRAINT match_events_reason CHECK (action = 'proposed' OR btrim(coalesce(reason, '')) <> '')
);
CREATE INDEX match_events_match ON match_events (match_id, at);

-- WHY a trigger and not only permissions: the app connects as the table owner, so GRANTs alone would
-- not stop it. Any UPDATE, DELETE or TRUNCATE fails; only INSERT is possible.
CREATE FUNCTION match_events_append_only() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'match_events is append-only (% blocked); add a new event instead', TG_OP
        USING ERRCODE = 'insufficient_privilege';
END $$;
CREATE TRIGGER match_events_no_update_delete BEFORE UPDATE OR DELETE ON match_events
    FOR EACH ROW EXECUTE FUNCTION match_events_append_only();
CREATE TRIGGER match_events_no_truncate BEFORE TRUNCATE ON match_events
    FOR EACH STATEMENT EXECUTE FUNCTION match_events_append_only();

-- One row per matcher run. WHY a watermark: after an alert load only alert rows with id above the
-- last finished run's watermark are new, so a monthly re-check reads ~100 rows, not 9,500.
-- direction 'purchases' = new purchases against all alerts; 'alerts' = new alerts against all purchases.
CREATE TABLE matcher_runs (
    id              bigserial   PRIMARY KEY,
    direction       text        NOT NULL CHECK (direction IN ('purchases', 'alerts')),
    -- WHY from and to: the run covered ids in (watermark_from, watermark]; the next run starts at watermark.
    watermark_from  bigint      NOT NULL DEFAULT 0,
    watermark       bigint,
    -- WHY jsonb counts: rows scanned, candidates, matches proposed per tier, already present.
    counts          jsonb       NOT NULL DEFAULT '{}' CHECK (jsonb_typeof(counts) = 'object'),
    -- WHY the thresholds: a match is only explainable with the settings that proposed it.
    settings        jsonb       NOT NULL DEFAULT '{}',
    started_at      timestamptz NOT NULL DEFAULT now(),
    -- WHY nullable: a run that crashed has no finish time and its watermark is not used.
    finished_at     timestamptz
);
CREATE INDEX matcher_runs_direction ON matcher_runs (direction, finished_at);
