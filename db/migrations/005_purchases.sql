-- 005: purchases, one row per medicine a household bought, read from a bill, strip, carton
-- or PDF invoice. Phase 10 matches these rows against quality_alerts.
--
-- WHY raw + normalised pairs (as in quality_alerts): matching uses batch_norm / product_norm,
-- made by the SAME functions as the alert table (app/alerts/normalise.py; a test checks it), so
-- "PSV-02/26" on a bill and "PSV0226" on a list meet. A person confirming a match sees *_raw.
--
-- WHY there is no patient or doctor column: BatchWatch needs what was bought, not who it was
-- for. Bills print patient and doctor names; they are blacked out of the stored image and never
-- extracted (docs/purchases.md, "Privacy").

CREATE TABLE purchases (
    id                bigserial   PRIMARY KEY,
    -- WHY sha256 of the upload: the same photo uploaded twice gives the same rows (idempotent),
    -- and the original bytes need not be kept. Only the redacted page is stored (stored_image).
    photo_sha256      text        NOT NULL CHECK (photo_sha256 ~ '^[0-9a-f]{64}$'),
    -- WHY line_no: one bill holds several medicines; a strip or carton is line 1.
    line_no           integer     NOT NULL DEFAULT 1 CHECK (line_no >= 1),
    -- WHY from the upload: Phase 9b adds a classifier; until then the person says what it is.
    input_type        text        NOT NULL CHECK (input_type IN ('bill', 'strip', 'carton', 'pdf_invoice')),
    product_raw       text,
    product_norm      text,
    brand_raw         text,
    batch_raw         text,
    batch_norm        text        CHECK (batch_norm IS NULL OR batch_norm ~ '^[A-Z0-9]+$'),
    mfg_raw           text,
    mfg_date          date,
    exp_raw           text,
    exp_date          date,
    -- WHY numeric, not float: money. MRP is per pack as printed; qty as printed on the bill.
    mrp               numeric(10, 2) CHECK (mrp IS NULL OR mrp >= 0),
    qty               numeric(10, 2) CHECK (qty IS NULL OR qty > 0),
    pharmacy_name     text,
    pharmacy_licence  text,       -- the drug licence number printed on the bill ("DL No.")
    invoice_no        text,
    purchase_date     date,
    -- WHY read_path: how the batch (the matching key) was read. qr = from the pack's QR code;
    -- table = a PDF text-layer table; ocr = Tesseract + rules; vision = Stage 2 model; manual = a person.
    read_path         text        NOT NULL CHECK (read_path IN ('qr', 'table', 'ocr', 'vision', 'manual')),
    -- WHY jsonb per field: {"batch": {"path": "qr", "confidence": 1.0, "calibrated": false}, ...}.
    -- Each field can come from a different path; confidences are kept with a flag saying whether
    -- they are calibrated (none are yet: there is no labelled purchase data to fit on).
    field_confidence  jsonb       NOT NULL DEFAULT '{}'::jsonb CHECK (jsonb_typeof(field_confidence) = 'object'),
    -- WHY qr_url is stored and never fetched: a URL in a QR code is untrusted input (it could be
    -- a tracking link or worse). A person may open it; the pipeline never does.
    qr_url            text,
    qr_payload        text,       -- the decoded QR text as read (no personal data: it is printed on the pack)
    -- WHY template_id: which registered pharmacy layout (Stage A) read this bill, for hit-rate reports.
    template_id       uuid        REFERENCES form_templates (id),
    preprocess_steps  jsonb       NOT NULL DEFAULT '[]'::jsonb,   -- which Stage 0 steps ran
    cost_inr          numeric(10, 4) NOT NULL DEFAULT 0 CHECK (cost_inr >= 0),   -- the upload's model spend, on line 1
    latency_ms        integer     CHECK (latency_ms IS NULL OR latency_ms >= 0),
    stored_image      text,       -- path of the REDACTED page under uploads/purchases/
    created_at        timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT purchases_photo_line UNIQUE (photo_sha256, line_no)
);

-- WHY: Phase 10 asks "which purchases have this batch?" for every alert row, and the reverse.
CREATE INDEX purchases_batch_norm ON purchases (batch_norm) WHERE batch_norm IS NOT NULL;
-- WHY trigram on both: bills and lists spell products differently; OCR misreads batches.
CREATE INDEX purchases_batch_trgm ON purchases USING gin (batch_norm gin_trgm_ops) WHERE batch_norm IS NOT NULL;
CREATE INDEX purchases_product_trgm ON purchases USING gin (product_norm gin_trgm_ops) WHERE product_norm IS NOT NULL;
