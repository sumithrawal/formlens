# MLflow: experiment, runs, registry, UI

Every FormLens eval logs to **one MLflow experiment, `formlens-cascade`**, stored in
`mlflow.db` (SQLite, git-ignored) with artifacts in `mlruns/` (git-ignored). The conventions
live in `app/cascade/tracking.py`; the registry helpers in `app/cascade/registry.py`.

## Structure

- **One parent run per script run** (tag `script=<name>`, `level=parent`), with **nested child
  runs per stage** (tag `stage=`: `stage1-ocr`, `stage2-vision`, `stageA-template`,
  `stageA-robustness`, `cascade`, `human`, and the calibration fits).
- **Matrix rows:** children that are a row of the eval matrix carry `matrix_row=` and `split=`
  tags (`OCR-only`, `meta/muse-ember-1.1 @ 0.85`, `Full cascade`, `All-human baseline`,
  `Stage A image`, `Stage A text`, `consistency`) and log the standard metric names
  (`official_accuracy`, `audited_accuracy`, `pct_auto_accepted`, `inr_per_doc`,
  `inr_per_correct_doc`, `ece`, `hit_at_3`, `median_latency_s` / `ocr_median_latency_s`, `consistency`).
- **Params on every run:** `model`, `split`, every threshold (`threshold_default`,
  `stage2_threshold`, per field type, `blur_threshold`, template zones, `jaccard_match`),
  `accuracy_floor`, `normaliser_version` (`app/cascade/normalize.py`), `calibration_version`
  (registry versions in use, e.g. `ocr=v1, vision=v1`), `git_sha` (with `-dirty` when the tree
  had uncommitted changes), `dataset_sha256` (the FUNSD zip).
- **Artifacts:** the CSVs, charts, EXPLAIN output and consistency report each script writes,
  attached to its parent run (the consistency CSV and report to its child run).

| Script | Parent run | Children |
|---|---|---|
| `scripts.fit_ocr_calibration` | `ocr-calibration-fit-…` | the fit; registers a new OCR calibrator version |
| `scripts.run_ocr_eval` | `ocr-eval-…` | `stage1-ocr` × validation, test (`OCR-only` rows) |
| `scripts.run_cascade_eval` | `cascade-eval-…` | `stage2-vision` per threshold × split, `cascade`, `human` |
| `scripts.run_template_eval` | `template-eval-…` | `stageA-template` per embedding × split |
| `scripts.run_robustness_eval` | `robustness-…` | `stageA-robustness` per embedding |
| `scripts.run_consistency` | `consistency-…` | `stage2-vision` (`consistency` row) |
| `scripts.smoke_eval --mlflow` | `smoke-eval` | matrix rows for split `smoke` (used in CI) |

`python -m scripts.build_eval_matrix` reads the newest child per `(matrix_row, split)` and
writes `reports/eval_matrix.{md,csv,png}`. It never reads the CSVs.

Older runs from before phase 7 are in the experiments `formlens-extraction` (milestone 1) and
`formlens-template-memory`. They are kept for history, and nothing reads them.

## Model registry: calibrators

| Registered model | What |
|---|---|
| `formlens-ocr-calibration` | Stage 1 isotonic calibration (fitted on all FUNSD train forms) |
| `formlens-vision-calibration-meta-muse-ember-1.1` | Stage 2 calibration (fitted on train forms 1–60) |

- Each fit registers a new version and moves the **`champion`** alias to it. The vision
  calibrator is registered only when it differs from the current champion.
- The evals, the consistency run, the fixture recorder and the API load
  `models:/<name>@champion`. Which version is in use is therefore a registry setting, recorded
  in every run's `calibration_version`.
- **Roll back:** point the alias at an older version, in the UI (model page → version → aliases) or with
  `MlflowClient().set_registered_model_alias(name, "champion", "<version>")`.
- CI has no registry. `scripts.record_smoke_fixtures` exports the champions as plain numbers in
  `tests/fixtures/recorded/*_calibration.json`, which the eval gate replays.
- Only load models you registered yourself: the sklearn flavour unpickles the file.

## Opening the UI through code-server

The MLflow UI must stay off the public internet too. Run it on localhost and open it through
code-server's built-in proxy, which sits behind the same login and HTTPS as the editor:

```bash
~/projects/formlens/scripts/mlflow_ui.sh
```

Then open `https://<your code-server host>/proxy/5000/` (the box's sslip.io address followed by
`/proxy/5000/`, with the trailing slash).

What the script does, and why (each point was tested through a code-server proxy on this box):

- `--host 127.0.0.1`: port 5000 stays off the network. Only code-server reaches it.
- `--allowed-hosts "*.sslip.io,localhost:*,127.0.0.1:*"`: code-server passes the browser's
  `Host` header through, and MLflow 3 refuses any host not listed with **403** (its DNS-rebinding
  guard). The wildcard keeps working after a reboot changes the IP. Other hosts are still refused.
- No `--static-prefix`: code-server's `/proxy/5000/` removes the prefix before forwarding, and
  the UI's asset and API links are relative, so they resolve under `/proxy/5000/`. (Use
  `/absproxy/5000/` together with `--static-prefix /absproxy/5000` only if you need the full path.)
- Stop it with Ctrl+C. It keeps no state of its own: everything is in `mlflow.db` and `mlruns/`.

In the UI: open **formlens-cascade**. Use the expand arrow on a parent run to see its children.
Filter with `tags.matrix_row = "Full cascade"` or `params.split = "test"`. **Models** shows the
registry and the `champion` alias.
