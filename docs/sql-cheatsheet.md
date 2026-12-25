# SQL cheatsheet: cascade tables

Open a SQL prompt on the dev database:

```bash
docker compose exec db psql -U formlens -d formlens
```

The tables (from `db/migrations/002_cascade_tables.sql`):

- `documents`: one row per scanned image (`dataset = 'funsd'`, `split` = train/test for benchmark forms)
- `extraction_attempts`: every stage's try at every field (value, confidence, accepted, cost)
- `gold_values`: the true value of each field (the answer key)
- `final_fields` (view): the latest accepted attempt per document and field

## 0. Practice data (run first, throw away at the end)

The cascade hasn't written real attempts yet, so this block makes fake ones for the 50 FUNSD
test forms. `BEGIN` opens a transaction; everything until `ROLLBACK` is visible only to you
and disappears when you roll back. Run the five queries in between.

```sql
BEGIN;

-- OCR reads every test field: right 70% of the time, fairly sure when right, unsure when wrong.
INSERT INTO extraction_attempts (document_id, field_name, stage, value, confidence, accepted, cost_inr, model)
SELECT document_id, field_name, 'ocr',
       CASE WHEN ok THEN expected_value ELSE 'garbled' END,
       conf, conf >= 0.9, 0, 'tesseract-5'
FROM (SELECT g.document_id, g.field_name, g.expected_value,
             r < 0.7 AS ok,
             round((CASE WHEN r < 0.7 THEN 0.6 + 0.4 * r2 ELSE 0.95 * r2 END)::numeric, 2) AS conf
      FROM (SELECT *, random() AS r, random() AS r2 FROM gold_values) g
      JOIN documents d ON d.id = g.document_id
      WHERE d.split = 'test') s;

-- Vision reads only the fields OCR didn't accept (0.35 INR each, a made-up practice price).
INSERT INTO extraction_attempts (document_id, field_name, stage, value, confidence, accepted, cost_inr, model)
SELECT document_id, field_name, 'vision',
       CASE WHEN r < 0.95 THEN expected_value ELSE 'wrong' END,
       conf, conf >= 0.9, 0.35, 'openai/gpt-4o'
FROM (SELECT a.document_id, a.field_name, g.expected_value,
             random() AS r, round((0.7 + 0.3 * random())::numeric, 2) AS conf
      FROM extraction_attempts a
      JOIN gold_values g USING (document_id, field_name)
      WHERE a.stage = 'ocr' AND NOT a.accepted) s;

-- A person fixes whatever vision didn't accept (2 INR per field, also made up).
INSERT INTO extraction_attempts (document_id, field_name, stage, value, confidence, accepted, cost_inr, model)
SELECT a.document_id, a.field_name, 'human', g.expected_value, 1, true, 2, 'human'
FROM extraction_attempts a
JOIN gold_values g USING (document_id, field_name)
WHERE a.stage = 'vision' AND NOT a.accepted;
```

When you're done with the queries below: `ROLLBACK;`

Why the random numbers are drawn in an inner `SELECT`: the confidence is used twice (stored,
and compared with 0.9 for `accepted`). Drawing it once per row in a subquery and reading it
twice keeps the two consistent; calling `random()` twice would give two different numbers.

## 1. Cost per document

```sql
SELECT d.id,                                   -- one output row per document
       d.split,
       sum(a.cost_inr)        AS cost_inr,     -- add up every attempt's cost
       count(*)               AS attempts      -- how many tries it took in total
FROM documents d                               -- start from documents...
JOIN extraction_attempts a ON a.document_id = d.id   -- ...pair each with its attempts
GROUP BY d.id, d.split                         -- collapse attempts into one row per document
ORDER BY cost_inr DESC                         -- most expensive first
LIMIT 10;                                      -- just the top 10
```

`JOIN ... ON` matches rows from two tables where the condition is true. `GROUP BY` turns
many rows into one per group, and `sum`/`count` summarise each group. Every column in the
`SELECT` that isn't inside `sum`/`count` must be in the `GROUP BY`.
For the average over all documents, wrap it:
`SELECT round(avg(cost_inr), 2) FROM ( ...query without ORDER BY/LIMIT... ) per_doc;`

## 2. Share of fields resolved at each stage

```sql
SELECT stage,                                              -- ocr / vision / human
       count(*)                                  AS fields,  -- fields finally resolved here
       round(100.0 * count(*) / sum(count(*)) OVER (), 1) AS pct  -- share of all resolved fields
FROM final_fields                                          -- the view: one accepted value per field
GROUP BY stage
ORDER BY pct DESC;
```

`final_fields` already picked the winning attempt per field, so counting its rows by stage
answers "who resolved it". `sum(count(*)) OVER ()` is a window function: it adds up the
per-group counts across all groups without collapsing the rows, which gives the total for
the percentage. `100.0` (not `100`) forces decimal division; `100 * 3 / 7` in integers is 42.

## 3. Worst fields for OCR

```sql
SELECT a.field_name,
       count(*)                                         AS reads,     -- OCR attempts on this field
       round(avg((lower(trim(a.value)) = lower(trim(g.expected_value)))::int), 2) AS accuracy
FROM extraction_attempts a
JOIN gold_values g USING (document_id, field_name)     -- same document and same field
WHERE a.stage = 'ocr'                                  -- only OCR's attempts
GROUP BY a.field_name
HAVING count(*) >= 5                                   -- ignore fields seen only once or twice
ORDER BY accuracy, reads DESC                          -- worst first; ties: most common first
LIMIT 10;
```

`USING (document_id, field_name)` is shorthand for `ON a.document_id = g.document_id AND
a.field_name = g.field_name`. The comparison `x = y` gives true/false; `::int` casts it to 1/0,
so `avg` of it is the fraction correct. `lower(trim(...))` ignores case and stray spaces, a
deliberately forgiving match. `HAVING` filters groups after `GROUP BY` (`WHERE` filters rows before).

## 4. Precision, recall and F1 of machine-accepted values

```sql
WITH scored AS (                                         -- a named sub-result, used below
    SELECT g.document_id, g.field_name,
           f.stage,                                      -- NULL if nothing was accepted
           f.stage IS NOT NULL AND f.stage <> 'human' AS machine_accepted,
           lower(trim(f.value)) = lower(trim(g.expected_value)) AS correct
    FROM gold_values g
    JOIN documents d ON d.id = g.document_id AND d.split = 'test'
    LEFT JOIN final_fields f USING (document_id, field_name)   -- keep gold rows with no answer
)
SELECT count(*) FILTER (WHERE machine_accepted)                        AS accepted,
       count(*) FILTER (WHERE machine_accepted AND correct)            AS correct,
       count(*)                                                        AS gold_fields,
       round(count(*) FILTER (WHERE machine_accepted AND correct)::numeric
             / nullif(count(*) FILTER (WHERE machine_accepted), 0), 3)  AS precision,
       round(count(*) FILTER (WHERE machine_accepted AND correct)::numeric
             / nullif(count(*), 0), 3)                                  AS recall
FROM scored;
```

This is the accuracy floor from `DESIGN.md`: only fields the *machine* accepted count, so
human fixes can't flatter the score. `LEFT JOIN` keeps every gold row even when no attempt
was accepted (its `f.` columns are NULL), which is what recall needs. `FILTER (WHERE ...)`
counts only matching rows. `nullif(x, 0)` turns a zero divisor into NULL, so you get an
empty result instead of a division-by-zero error. F1 is `2 * p * r / (p + r)`; work it out
from the two numbers, or wrap the query and compute it.

## 5. Cost per correctly extracted document

```sql
WITH per_doc AS (
    SELECT g.document_id,
           bool_and(coalesce(lower(trim(f.value)) = lower(trim(g.expected_value)), false))
               AS all_correct                         -- true only if every field is right
    FROM gold_values g
    LEFT JOIN final_fields f USING (document_id, field_name)
    JOIN documents d ON d.id = g.document_id AND d.split = 'test'
    GROUP BY g.document_id
),
cost AS (
    SELECT sum(a.cost_inr) AS total_inr               -- everything we spent, right or wrong
    FROM extraction_attempts a
    JOIN documents d ON d.id = a.document_id AND d.split = 'test'
)
SELECT (SELECT total_inr FROM cost)                         AS total_inr,
       count(*) FILTER (WHERE all_correct)                  AS correct_docs,
       count(*)                                             AS docs,
       round((SELECT total_inr FROM cost)
             / nullif(count(*) FILTER (WHERE all_correct), 0), 2) AS inr_per_correct_doc
FROM per_doc;
```

The number the cascade minimises. `bool_and` is true only if every row in the group is
true. `coalesce(x, false)` treats a missing answer (NULL) as wrong; without it one NULL would
make the whole `bool_and` NULL. The `cost` CTE adds up all spending, including wasted
attempts, because those cost money too. In this practice data humans fix everything, so most
documents come out correct; with real data the human stage is where the cost shows up.

## Two more to try on your own

```sql
-- How sure is OCR when it's right vs wrong? (a first look at calibration)
SELECT (lower(trim(a.value)) = lower(trim(g.expected_value))) AS correct,
       round(avg(a.confidence)::numeric, 2) AS avg_conf, count(*)
FROM extraction_attempts a JOIN gold_values g USING (document_id, field_name)
WHERE a.stage = 'ocr' GROUP BY 1;

-- Is the planner using the index? Look for "Index Scan using extraction_attempts_stage_created_idx".
-- (Run it while the practice rows exist. On a near-empty table Postgres may pick "Seq Scan":
-- reading a tiny table directly is cheaper than using an index, and that is fine.)
EXPLAIN SELECT * FROM extraction_attempts WHERE stage = 'ocr' AND created_at > now() - interval '7 days';
```

```sql
ROLLBACK;   -- throws away all the practice attempts
```
