-- 004: quality_alerts, one row per batch that a regulator's list declared Not of Standard
-- Quality (NSQ) or spurious. BatchWatch matches household purchases against this table.
--
-- WHY raw + normalised pairs: lists write the same batch and date many ways ("PSV-02/26",
-- "Apr-24", "1/10/2025"). Matching uses the *_norm / *_date columns; a person checking a
-- possible match must see exactly what the regulator published, so *_raw is never changed.

-- WHY pg_trgm: bills and strip photos spell product names differently from the lists
-- ("CARDACE 5 TAB" vs "Ramipril Tablets IP (Cardace 5)"); trigram similarity finds near names.
CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE TABLE quality_alerts (
    id            bigserial   PRIMARY KEY,
    -- WHY kind: NSQ (failed a test) and spurious (fake) are separate lists with different
    -- urgency; the same batch can appear on both.
    kind          text        NOT NULL CHECK (kind IN ('nsq', 'spurious')),
    product_raw   text        NOT NULL,
    -- WHY product_norm NOT NULL: a row without a product name is rejected by the loader;
    -- the trigram index needs text to search.
    product_norm  text        NOT NULL CHECK (product_norm <> ''),
    -- WHY brand_raw: the portal gives the brand separately ("Cardace 5"); bills print brands.
    brand_raw     text,
    batch_raw     text,
    -- WHY batch_norm may be NULL: some lists say "Not mentioned". The alert still matters
    -- (product-level warning), but it can never match on batch.
    batch_norm    text        CHECK (batch_norm IS NULL OR batch_norm ~ '^[A-Z0-9]+$'),
    mfg_raw       text,
    -- WHY date, not text: expiry/manufacture comparisons ("was my strip from that period?").
    -- Month-precision values are stored as the 1st of the month; NULL when unparseable.
    mfg_date      date,
    exp_raw       text,
    exp_date      date,
    manufacturer  text,
    reason        text,       -- the failed test, e.g. "Assay", "Dissolution", "Misbranded and Spurious"
    lab           text,       -- reporting lab or state, e.g. "CDL, Kolkata", "FDAL, Mumbai"
    source        text        NOT NULL CHECK (source IN ('cdsco_portal', 'cdsco_pdf', 'mh_fda')),
    source_url    text,
    -- WHY alert_month nullable: the Maharashtra page is one cumulative table with no month.
    alert_month   date        CHECK (alert_month IS NULL OR extract(day FROM alert_month) = 1),
    fetched_at    timestamptz NOT NULL,                      -- when the raw file was downloaded
    loaded_at     timestamptz NOT NULL DEFAULT now(),
    -- WHY raw_sha256: traces every row to the cached file in data/alerts/ it was parsed from.
    raw_sha256    text        NOT NULL,
    -- WHY this natural key: one lab reporting one batch of one product in one month on one
    -- list is one alert. Re-loading the same file, or a later file repeating it, must not add a
    -- copy (the loader uses ON CONFLICT DO NOTHING). source is part of the key on purpose: the
    -- same alert published by two regulators stays as two rows, so each keeps its own evidence.
    -- NULLS NOT DISTINCT (PG 15+): rows without batch, lab or month still deduplicate.
    CONSTRAINT quality_alerts_natural_key UNIQUE NULLS NOT DISTINCT
        (source, kind, product_norm, batch_norm, lab, alert_month)
);

-- WHY: the main lookup is "is this purchased batch on any list?", an exact batch_norm match.
-- Partial, because rows without a batch can never answer that question.
CREATE INDEX quality_alerts_batch_norm ON quality_alerts (batch_norm) WHERE batch_norm IS NOT NULL;
-- WHY a second, trigram index on batch_norm: OCR on a crumpled strip misreads one character;
-- similarity search finds "8NG022" when the list says "4NG022", for a person to confirm.
CREATE INDEX quality_alerts_batch_trgm ON quality_alerts USING gin (batch_norm gin_trgm_ops)
    WHERE batch_norm IS NOT NULL;
-- WHY GIN trigram on product_norm: similarity (%) and ILIKE searches over product names.
CREATE INDEX quality_alerts_product_trgm ON quality_alerts USING gin (product_norm gin_trgm_ops);
-- WHY: "re-check past purchases when a new list arrives" reads one month's new rows.
CREATE INDEX quality_alerts_alert_month ON quality_alerts (alert_month);
