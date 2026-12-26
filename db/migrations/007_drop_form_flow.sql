-- 007: drop the original FormLens form-flow tables, submissions and review_events.
--
-- WHY: they belonged to the first FormLens flow (POST /templates/scan -> /templates/{id}/decision ->
-- /forms/{id}/submissions), removed in v1.1.0. Nothing in BatchWatch, the CI gate or the FUNSD benchmark
-- read or wrote them (audit, 2026-12-26). form_templates stays: BatchWatch keeps its bill templates there
-- (Stage A, migration 003) and purchases.template_id references it. Migrations 001-006 are not edited;
-- an older database keeps its history, this file only removes the two tables going forward.
-- IF EXISTS: safe on a database where they were already dropped by hand.

DROP TABLE IF EXISTS submissions;
DROP TABLE IF EXISTS review_events;
