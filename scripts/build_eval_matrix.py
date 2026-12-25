"""Build the evaluation matrix from MLflow (not from the CSVs).

    python -m scripts.build_eval_matrix                       # reports/eval_matrix.{md,csv,png}
    python -m scripts.build_eval_matrix --splits smoke --out reports/ci/eval_matrix    # CI

Reads the newest child run of experiment "formlens-cascade" for each (matrix_row, split) tag
pair (docs/mlflow.md), so every number traces to one run, its params and its git SHA. Rows that
no eval has logged yet show "–". Writes one table per split.
"""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

from app.cascade.tracking import DEFAULT_URI, EXPERIMENT

COLUMNS = [  # (metric key, header, format, higher is better)
    ("official_accuracy", "Official accuracy", "{:.3f}", True),
    ("audited_accuracy", "Audited accuracy*", "{:.3f}", True),
    ("pct_auto_accepted", "% auto-accepted", "{:.1%}", True),
    ("inr_per_doc", "₹/doc", "{:.2f}", False),
    ("inr_per_correct_doc", "₹/correct doc", "{:.2f}", False),
    ("ece", "ECE", "{:.3f}", False),
    ("hit_at_3", "hit@3", "{:.3f}", True),
    ("median_latency_s", "Median latency (s/doc)", "{:.1f}", False),
    ("consistency", "Consistency", "{:.1%}", True),
]
MODEL = "meta/muse-ember-1.1"


def fetch(splits: list[str]) -> dict[tuple[str, str], dict]:
    """{(matrix_row, split): {"metrics": ..., "params": ..., "run_id": ..., "git_sha": ...}} — newest run wins."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", DEFAULT_URI))
    exp = mlflow.get_experiment_by_name(EXPERIMENT)
    if exp is None:
        raise SystemExit(f"No MLflow experiment {EXPERIMENT!r}: run the evals first (docs/mlflow.md).")
    runs = mlflow.search_runs([exp.experiment_id], filter_string="tags.level = 'child'",
                              order_by=["attributes.start_time DESC"], output_format="list", max_results=50000)
    out: dict[tuple[str, str], dict] = {}
    for r in runs:
        row, split = r.data.tags.get("matrix_row"), r.data.tags.get("split")
        if row and split in splits and (row, split) not in out:
            out[(row, split)] = {"metrics": r.data.metrics, "params": r.data.params, "run_id": r.info.run_id,
                                 "git_sha": r.data.params.get("git_sha", "?")}
    return out


def order_rows(found: dict[tuple[str, str], dict]) -> list[str]:
    """OCR-only, the model at each threshold (ascending), full cascade, all-human, Stage A image, text."""
    ember = sorted({r for r, _ in found if r.startswith(f"{MODEL} @ ")}, key=lambda r: float(r.rsplit("@", 1)[1]))
    return ["OCR-only", *ember, "Full cascade", "All-human baseline", "Stage A image", "Stage A text"]


def assemble(found: dict[tuple[str, str], dict], split: str) -> list[dict]:
    """One dict per matrix row: the COLUMNS metrics plus provenance. Derived cells are noted in the footnotes."""
    consistency = found.get(("consistency", "validation"), {}).get("metrics", {})
    stage_a = found.get(("Stage A image", split), {}).get("metrics", {})
    rows = []
    for name in order_rows(found):
        src = found.get((name, split))
        m = dict(src["metrics"]) if src else {}
        if name.startswith(f"{MODEL} @ ") or name == "Full cascade":
            if "ocr_median_latency_s" in m and "stage2_median_latency_s" in consistency:
                m["median_latency_s"] = m["ocr_median_latency_s"] + consistency["stage2_median_latency_s"]
            if split == "validation" and "consistency" in consistency:
                m["consistency"] = consistency["consistency"]
        if name == "Full cascade" and "hit_at_3" in stage_a:
            m["hit_at_3"] = stage_a["hit_at_3"]
        label = name
        if name == "Full cascade" and src:
            t = src["params"].get("stage2_threshold", "?")
            how = src["params"].get("threshold_choice", "").replace(" (floor not met)", ", floor not met")
            label = f"Full cascade @ {float(t):.2f}: {how}" if t not in ("?", "-") else name
        rows.append({"row": label, **{k: m.get(k) for k, *_ in COLUMNS},
                     "run_id": src["run_id"] if src else "", "git_sha": src["git_sha"] if src else ""})
    return rows


def fmt(v, f: str) -> str:
    return "–" if v is None else f.format(v)


FOOTNOTES = """\
- Official accuracy: accepted-field accuracy against the FUNSD gold; it decides every threshold.
  *Audited: with `data/funsd_errata.csv` applied; biased upward, because only fields where the
  model disagreed with the gold were checked. Report only.
- A row's fields not accepted by a machine go to a person at ₹0.83/field (assumption: ₹300/hour,
  ~10 s/field), counted in ₹/doc. The all-human row assumes a person is always right (not measured),
  so it has no accuracy. ₹ are notional (list price), whether or not the answer was cached.
- ECE: expected calibration error of the confidences that row's deciding stage uses (OCR rows: OCR;
  model rows: Stage 2). OCR calibration is fitted on all train forms, so its validation ECE is
  in-sample. hit@3: Stage A template memory; the full cascade row shows the chosen (image) memory.
  FUNSD rarely repeats a layout: 17 of 149 validation and 3 of 50 test forms have a true match,
  so test hit@3 rests on 3 forms.
- Latency: Stage 0+1 measured in the eval run, plus the Stage 2 median measured once, live, in
  the consistency run (the evals answer Stage 2 from the cache, which takes no time).
- Consistency: share of fields with the same value when the 40 validation forms were sent again
  with the cache bypassed (temperature 0). Measured once, on validation.
- Thresholds at or above 0.95 accept nothing from the model: everything goes to a person."""


def markdown(tables: dict[str, list[dict]], found: dict) -> str:
    out = ["# Evaluation matrix", "",
           f"Built by `python -m scripts.build_eval_matrix` from MLflow experiment `{EXPERIMENT}`, newest child "
           "run per row. Model: `" + MODEL + "`.", ""]
    if "validation" in tables:
        out += ["No row meets the 0.95 accuracy floor on validation, so no threshold is chosen; the full cascade "
                "row uses the most accurate validation threshold.", ""]
    if "smoke" in tables:
        out += ["Smoke set (CI): 10 FUNSD test forms, Stage 2 replayed from `tests/fixtures/recorded/`, so latency "
                "excludes Stage 2 and consistency is not measured. Too small to compare with the full test table.", ""]
    for split, rows in tables.items():
        out += [f"## {split.capitalize()}", "",
                "| Row | " + " | ".join(h for _, h, _, _ in COLUMNS) + " |",
                "|---|" + "---:|" * len(COLUMNS)]
        for r in rows:
            out.append(f"| {r['row']} | " + " | ".join(fmt(r[k], f) for k, _, f, _ in COLUMNS) + " |")
        out.append("")
    shas = sorted({v["git_sha"] for v in found.values()})
    out += ["## Notes", "", FOOTNOTES, "", f"Source runs' git SHAs: {', '.join(f'`{s[:12]}`' for s in shas)}. "
            "Per-cell run ids: the CSV.", ""]
    return "\n".join(out)


def heatmap(tables: dict[str, list[dict]], path: Path) -> None:
    """Each column coloured on its own scale, darker = better within that column; empty = grey."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap

    ramp = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac"])
    n = sum(len(r) for r in tables.values())
    fig, axes = plt.subplots(len(tables), 1, figsize=(13, 0.36 * n + 1.6 * len(tables)), squeeze=False)
    for ax, (split, rows) in zip(axes[:, 0], tables.items()):
        grid = np.full((len(rows), len(COLUMNS)), np.nan)
        for j, (k, _, _, higher) in enumerate(COLUMNS):
            vals = np.array([np.nan if r[k] is None else r[k] for r in rows], dtype=float)
            if np.isfinite(vals).sum():
                lo, hi = np.nanmin(vals), np.nanmax(vals)
                score = (vals - lo) / (hi - lo) if hi > lo else np.where(np.isfinite(vals), 1.0, np.nan)
                grid[:, j] = score if higher else 1 - score
        masked = np.ma.masked_invalid(grid)
        ramp.set_bad("#efefef")
        ax.imshow(masked, cmap=ramp, vmin=0, vmax=1, aspect="auto")
        for i, r in enumerate(rows):
            for j, (k, _, f, _) in enumerate(COLUMNS):
                dark = np.isfinite(grid[i, j]) and grid[i, j] > 0.55
                ax.text(j, i, fmt(r[k], f), ha="center", va="center", fontsize=8,
                        color="#ffffff" if dark else "#191919")
        ax.set_xticks(range(len(COLUMNS)), [h for _, h, _, _ in COLUMNS], fontsize=8)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(rows)), [r["row"] for r in rows], fontsize=8)
        ax.set_title(f"{split.capitalize()}: darker = better within each column; grey = not measured",
                     fontsize=10, loc="left", color="#191919", pad=24)
        ax.tick_params(length=0, colors="#191919")
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks(np.arange(-0.5, len(COLUMNS)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
        ax.grid(which="minor", color="#ffffff", linewidth=2)
        ax.tick_params(which="minor", length=0)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, facecolor="#ffffff")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--splits", nargs="+", default=["validation", "test"])
    ap.add_argument("--out", type=Path, default=Path("reports/eval_matrix"), help="path stem for .md/.csv/.png")
    args = ap.parse_args()

    found = fetch(args.splits + ["validation"])          # consistency is logged on validation
    tables = {s: assemble(found, s) for s in args.splits}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    md = markdown(tables, {k: v for k, v in found.items() if k[1] in args.splits or k[0] == "consistency"})
    args.out.with_suffix(".md").write_text(md)
    with open(args.out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["split", "row", *[k for k, *_ in COLUMNS], "run_id", "git_sha"])
        w.writeheader()
        for s, rows in tables.items():
            w.writerows({"split": s, **r} for r in rows)
    heatmap(tables, args.out.with_suffix(".png"))
    print(md)
    print(f"Saved {args.out}.md, .csv, .png")


if __name__ == "__main__":
    main()
