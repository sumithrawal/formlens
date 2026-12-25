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
| `eval-gate` | `python -m scripts.smoke_eval` on 10 FUNSD test forms; posts the table as a PR comment (updated in place) and in the run summary | accuracy below the floor, ₹ per correct document up > 10%, or a replay miss |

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

### Updating the baseline on purpose

Only when a change is *meant* to move the numbers (a better prompt, a new model, a new threshold):

1. If the prompt, model or field list changed, run the live eval first so the new responses are in
   `data/cache/`: `python -m scripts.run_cascade_eval --plan`, then without `--plan` (paid calls).
2. `python -m scripts.record_smoke_fixtures` (rewrites `tests/fixtures/recorded/`; no calls).
3. `python -m scripts.smoke_eval --write-baseline`.
4. Commit the fixtures and `reports/baseline.json` together, and say why in the PR description.
   A reviewer sees the old and new numbers side by side in the eval-gate comment.

Never update the baseline to make a red gate green without a reason you can write down.

### Current state (2026-12-25): the gate is red

On the smoke set, Stage 2 at the configured 0.90 accepts 35 fields and 31 are right: accuracy
0.886, below the 0.95 floor. This matches the full test split (0.907 at 0.90) and the Phase 3
finding that no model met the floor. The gate is doing its job. To make it pass, either the
cascade gets better (a model, prompt or calibration that meets the floor on validation), or
Stage 2's threshold moves up (at 0.95 ember accepts nothing, so everything goes to a person and
cost per correct document rises). Lowering the floor would be the wrong fix.

## CD (`.github/workflows/cd.yml`): every push to main

Builds the `Dockerfile` (API only: `requirements-api.txt`, Tesseract, migrations; runs as a
non-root user, with a health check) and pushes `ghcr.io/sumithrawal/formlens:<full commit sha>` and
`:latest`, logging in with the per-run `GITHUB_TOKEN` (`packages: write`). Layers are cached in the
GitHub Actions cache. CD does not wait for CI on main; branch protection (below) makes sure only
green PRs reach main.

## Deploy on the box (pull)

`scripts/deploy.sh`: `docker compose --profile deploy pull api`, `up -d`, migrations from the new
image, then up to 60 s of `curl http://127.0.0.1:8000/health`; on failure it prints the API logs and
exits 1. Roll back with `FORMLENS_TAG=<older sha> scripts/deploy.sh`. The API listens on
127.0.0.1:8000 only; Caddy, code-server and cron are unchanged.

One-time setup on the box (not done yet; do it after the first image exists on ghcr.io):

1. The repo is private, so its package is too. Log Docker in with a token that can read packages:
   `gh auth refresh -s read:packages`, then `gh auth token | docker login ghcr.io -u sumithrawal --password-stdin`.
2. Run it once by hand: `scripts/deploy.sh`.
3. To run it at boot: `sudo cp deploy/formlens-deploy.service /etc/systemd/system/ && sudo systemctl daemon-reload && sudo systemctl enable formlens-deploy.service`.

## Turning on branch protection for main (you do this; nothing here changes GitHub settings)

The check names only show up in the list after CI has run once (on the PR).

1. GitHub → the formlens repo → **Settings** → **Rules** → **Rulesets** → **New ruleset** →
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
