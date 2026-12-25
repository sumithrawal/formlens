-- 003: Stage A template memory (docs/DESIGN.md, Stage A; Phase 4).
-- Applied once by scripts/migrate.py inside one transaction.

-- WHY keep image_embedding vector(512): CLIP ViT-B/32 image embeddings are 512 numbers, and
-- the column already exists from 001. text_embedding holds all-MiniLM-L6-v2 embeddings
-- (384 numbers) of the template's field labels.
ALTER TABLE form_templates ADD COLUMN text_embedding vector(384);

-- WHY: benchmark templates (e.g. 'funsd') must be easy to filter in or out, as in documents.
ALTER TABLE form_templates ADD COLUMN dataset text NULL;

-- WHY: only confirmed templates may carry embeddings, so a draft or rejected layout can never
-- be matched, whatever query is written later. Superseding a template means clearing them.
ALTER TABLE form_templates ADD CONSTRAINT form_templates_embeddings_confirmed_only
    CHECK (status = 'confirmed' OR (image_embedding IS NULL AND text_embedding IS NULL));

-- HNSW = a graph index for approximate nearest-neighbour search. vector_cosine_ops makes it
-- serve ORDER BY embedding <=> query (cosine distance).
-- WHY the planner may skip these: with a few hundred rows a sequential scan that computes every
-- distance and sorts is estimated (correctly) to be cheaper than walking the graph, so EXPLAIN
-- shows "Seq Scan" until the table is large. The index also only helps an
-- ORDER BY <=> ... LIMIT k query; the status filter is applied after the index returns rows.
CREATE INDEX form_templates_image_embedding_hnsw
    ON form_templates USING hnsw (image_embedding vector_cosine_ops);
CREATE INDEX form_templates_text_embedding_hnsw
    ON form_templates USING hnsw (text_embedding vector_cosine_ops);
