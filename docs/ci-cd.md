# CI/CD

```
pull request / push to main          push to main                     the box (EC2)
┌──────┐   ┌──────┐   ┌───────────┐   ┌───────────────────────┐        ┌──────────────────────────┐
│ lint │ → │ test │ → │ eval-gate │   │ CD: build image, push │  pull  │ scripts/deploy.sh        │
└──────┘   └──────┘   └───────────┘   │ ghcr.io/…:<sha>,latest│ ─────→ │ pull, up -d, migrate,    │
  ci.yml                              └───────────────────────┘        │ health check (on boot)   │
                                        cd.yml                         └──────────────────────────┘
```

## CI (`.github/workflows/ci.yml`): every pull request and every push to main

| Job | What it does | Fails when |
|---|---|---|
| `lint` | `ruff check .` (rules in `pyproject.toml`: pycodestyle, pyflakes, import order, bugbear) | style or obvious bug |
| `test` | Postgres 16 + pgvector as a service container, Tesseract from apt, `python -m scripts.migrate`, then `pytest` | any test fails |
| `eval-gate` | `python -m scripts.smoke_eval` on 10 FUNSD test forms; posts the table as a PR comment (updated in place) and in the run summary, with the 0.95 floor shown as a target (✅/❌) | a regression against `reports/baseline.json` (accuracy drops, or ₹ per correct document up > 10%), or a replay miss |
| `eval-gate` (same job) | `python -m scripts.bw_gate`: BatchWatch planted matching + rendered end-to-end on the synthetic fixture alert list | strong+possible recall down more than 0.05, or false alarms up more than 1.0 per 100 clean purchases, on either set, or end-to-end silently missed up more than 0.05, against `reports/baseline.json["batchwatch"]` |

Jobs run in that order (`needs:`), so a lint error costs seconds, not a full test run. Shared
setup lives in `.github/actions/setup` (Python 3.12 + pip cache, Tesseract, `pip install -r
requirements.txt -c constraints.txt`, and the FUNSD zip, cached by its SHA-256 and verified every
time). No secrets are used: the only token is the automatic `GITHUB_TOKEN`, which the eval-gate job
uses only to comment on the PR.

### The eval gate and its recordings

- `tests/fixtures/recorded/` holds real Stage 2 responses (meta/muse-ember-1.1, from the
  2026-12-25 live run), the CLIP image embeddings of the 149 train forms (Stage A memory) and of
  the 10 smoke forms, and both calibrators as plain JSON (no pickles). FUNSD is public and the
  responses hold no keys (a test checks this).
- `app/cascade/replay.py` serves them. Recordings are keyed by form + prompt + model + request
  parameters. A miss (changed prompt, schema, model or field list) stops the run with exit 2.
  Nothing is ever fetched live: the replay provider raises if it is called at all.
- Stage 0 (OpenCV) and Stage 1 (Tesseract) run for real, Stage A runs real SQL against the
  service container's pgvector, and Stage 2 is replayed.
- The smoke set (`smoke_set.json` lists why each form is in it): 3 easy, 2 medium, 3 hard with
  wrong machine-accepted values, the largest form (43 fields) and a single-field form.
- `reports/baseline.json` is the committed reference; `reports/smoke.json` / `smoke.md` are each
  run's output (git-ignored).

### The BatchWatch gate (replay gate, Phase 11)

A replay gate runs a frozen input through the real code and compares the output with a committed
baseline: same inputs, so any change in the numbers comes from a change in code or dependencies.

- Inputs, all in the repo: `tests/fixtures/batchwatch/alerts.jsonl` (147 **synthetic** alert rows,
  `python -m scripts.make_bw_fixture`, fixed seed; the regulator lists may not be reproduced, so CI
  never sees them), the Phase 10 planting code (`scripts/build_planted_set.py`, seed 10) and the
  renderer (`scripts/e2e_render.py`, fixed seeds).
- Two sets: **matching** (every planted purchase straight into `purchases`, no images) and
  **end-to-end** (40 test-split alert groups printed on drawn bills and strips, degraded, then
  Stage 0 → Tesseract → purchases → matcher). Schemas `bw_ci` and `bw_ci_e2e`, dropped afterwards.
- Gated: strong+possible recall and false alarms per 100 clean purchases on both sets; silently missed
  positives on the end-to-end set.
- Report: run summary, the PR comment (below the smoke table), artifact `eval-matrix`
  (`reports/ci/batchwatch_gate.{md,json}`).

**Tolerance: recall may drop by 0.05, false alarms may rise by 1.0 per 100 clean purchases, and (end-to-end)
the silently missed share of positives may rise by 0.05.** Silently missed = read and stored, and no strong or
possible match, so the user is told nothing; a needs_retake is not silent (POST /purchases says so). It has
the same tolerance as recall because, at a fixed number of retakes, a silent miss is a lost catch. It is gated
separately because a change can also turn retakes into silent misses (say, a looser blur check) while recall
stays put. Why these sizes:
- Run to run on one machine the numbers are identical (checked: two runs, same JSON), so the
  tolerance is not for noise in the code.
- The first CI run (2026-12-26, run 51895910850) matched the dev box item for item too. The tolerance is
  headroom for when the runner image updates and the two stop being byte-identical: libjpeg, OpenCV and Tesseract
  builds can turn one borderline character. On the end-to-end set one positive is 1/40 = 0.025 of
  recall and one false alarm is about 1.4 per 100 (70 clean purchases). 0.05 lets two borderline
  positives flip; 1.0 per 100 lets no false alarm be added on the end-to-end set and at most two on the
  matching set (212 negatives). A real regression (a Stage 0 step switched off, a normaliser change, a
  threshold moved) moves several items at once and still fails.
- It is not a confidence interval. The bootstrap intervals in the report are much wider (n is
  small): the gate asks "did this change make the same inputs come out worse", not "is the system
  good enough", which is the eval matrix's job.

Updating it on purpose: `python -m scripts.bw_gate --write-baseline`, commit `reports/baseline.json`
with the change that moved the numbers and say why in the PR. `smoke_eval --write-baseline` keeps the
`batchwatch` part of the file (each script owns its own part).

### Updating the baseline on purpose

Only when a change is *meant* to move the numbers (a better prompt, a new model, a new threshold):

1. If the prompt, model or field list changed, run the live eval first so the new responses are in
   `data/cache/`: `python -m scripts.run_cascade_eval --plan`, then without `--plan` (paid calls).
2. `python -m scripts.record_smoke_fixtures` (rewrites `tests/fixtures/recorded/`; no calls).
3. `python -m scripts.smoke_eval --write-baseline`.
4. Commit the fixtures and `reports/baseline.json` together, and say why in the PR description.
   A reviewer sees the old and new numbers side by side in the eval-gate comment.

Never update the baseline to make a red gate green without a reason you can write down.

### Why the gate checks regressions, and the floor is only a target (for now)

The gate fails on two things only: the cascade got worse than the committed baseline (accuracy
dropped at all, or ₹ per correct document rose more than 10%), or a recording is missing. The
0.95 accuracy floor is shown in the PR comment as a target, ✅ met or ❌ not met, but does not fail
the check.

Why: no model meets the floor yet. On the smoke set Stage 2 at 0.90 accepts 35 fields and 31 are
right (0.886); on validation the best is 0.941, and Phase 3 chose no model. A gate on the floor would
be red on every PR, whatever the PR does, so it would stop telling good changes from bad ones,
and a required check that is always red gets switched off or ignored. A regression gate stays
useful: it blocks a change that makes things worse and lets an improvement through.

The floor becomes a hard gate once a model meets it on validation (`scripts.run_cascade_eval`
picks a threshold), since from then on falling below it is a regression. To switch: make
`gate()` in `scripts/smoke_eval.py` also fail when `meets_floor()` is False, and refresh the
baseline in the same PR.

Baseline history: 2026-12-25 first baseline (human ₹5.00/field placeholder, ₹57.30 per correct
document); 2026-12-25 refreshed after `human_review_inr_per_field` was set to ₹0.83 (assumption:
₹300/hour reviewer, ~10 s per field): ₹9.64 per correct document, accuracy unchanged at 0.886;
2026-12-25 refreshed after the class-(b) normaliser rules and the calibration refit (the committed
calibrators changed): accuracy 0.900 official / 0.957 audited, ₹6.41 per correct document official.

CI artifacts added in phase 7 (report only; the gate rules are unchanged):

- `validation-docs` (job `test`): pytest's junit file, plus `docs/validation` rebuilt for that
  run (requirement → tests → result, with the run's link). The step fails if a requirement names
  a test that is missing or not passing.
- `eval-matrix` (job `eval-gate`): the smoke run logs to a throwaway MLflow store inside the job
  (`MLFLOW_TRACKING_URI=sqlite:///mlflow-ci.db`), and `scripts.build_eval_matrix --splits smoke`
  reads it back. Stage 2 is replayed there, so latency excludes Stage 2 and consistency is not measured.

The PR comment shows two scores: official FUNSD gold (gated on, and the headline) and audited gold
(`data/funsd_errata.csv` applied; report only). The audit checked only fields where the model
disagreed with the gold, so the audited score is biased upward and never decides anything.

## CD (`.github/workflows/cd.yml`): every push to main

Builds the `Dockerfile` (API only: `requirements-api.txt`, Tesseract, migrations; runs as a
non-root user, with a health check) and pushes `ghcr.io/sumithrawal/batchwatch:<full commit sha>` and
`:latest`, logging in with the per-run `GITHUB_TOKEN` (`packages: write`). Layers are cached in the
GitHub Actions cache. CD does not wait for CI on main; branch protection (below) makes sure only
green PRs reach main.

## Deploy on the box (pull)

`scripts/deploy.sh`: `docker compose --profile deploy pull api`, `up -d`, migrations from the new
image, then up to 60 s of `curl http://127.0.0.1:8000/health`; on failure it prints the API logs and
exits 1. Roll back with `BATCHWATCH_TAG=<older sha> scripts/deploy.sh` (images before v1.0.0 are under `ghcr.io/sumithrawal/formlens`). The API listens on
127.0.0.1:8000 only; Caddy, code-server and cron are unchanged.

One-time setup on the box (done; v1.0.0 deployed 2026-12-26, and the boot service in step 3 is enabled):

1. No login: `ghcr.io/sumithrawal/batchwatch` is public, so the box pulls it anonymously (checked 2026-12-26 after
   `docker logout ghcr.io`: `docker pull ghcr.io/sumithrawal/batchwatch:1.0.0` works). A saved login that has gone
   stale is worse than none: ghcr then answers "denied", even for a public image. That is why the first deploy of
   v1.0.0 failed. If the package is ever made private again, save a classic token that has only `read:packages`
   with `docker login ghcr.io -u sumithrawal`. Don't use `gh auth token`: it expires within hours.
2. Run it once by hand: `scripts/deploy.sh`.
3. To run it at boot: `sudo cp deploy/formlens-deploy.service /etc/systemd/system/ && sudo systemctl daemon-reload && sudo systemctl enable formlens-deploy.service`.

## Turning on branch protection for main (you do this; nothing here changes GitHub settings)

The check names only show up in the list after CI has run once (on the PR).

1. GitHub → the batchwatch repo (https://github.com/sumithrawal/batchwatch) → **Settings** → **Rules** → **Rulesets** → **New ruleset** →
   **New branch ruleset** (or the older **Branches → Add branch protection rule**).
2. Name it `main`, set **Enforcement status: Active**, **Target branches → Add target → Include
   default branch**.
3. Tick **Require a pull request before merging**.
4. Tick **Require status checks to pass**, then **Add checks** and pick `lint`, `test` and
   `eval-gate` (source: GitHub Actions). Tick **Require branches to be up to date before merging**.
5. Tick **Block force pushes**, keep **Restrict deletions** ticked, then **Create**.

Note: on a private repo, rulesets and branch protection need a paid plan (GitHub Pro / Team).
On the Free plan the page says so; the checks still run and show on every PR, they just can't
block the merge.

### Deploying an image built on the box (v1.0.0)

The image is `ghcr.io/sumithrawal/batchwatch` from v1.0.0 on; images from before are under
`ghcr.io/sumithrawal/formlens`. To check a branch before it is merged (CD only publishes from main and `v*`
tags), build it here and deploy without pulling:

    docker build -t ghcr.io/sumithrawal/batchwatch:pr-check .
    BATCHWATCH_SKIP_PULL=1 BATCHWATCH_TAG=pr-check scripts/deploy.sh

Checked 2026-12-26 with the 2.64 GB image (CPU torch): healthy, migrations up to date, free disk 23 GB → 19 GB.
