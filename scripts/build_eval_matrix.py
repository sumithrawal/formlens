"""Build the evaluation matrix from MLflow (not from the CSVs).

    python -m scripts.build_eval_matrix                       # reports/eval_matrix.{md,csv,png}
    python -m scripts.build_eval_matrix --splits smoke --out reports/ci/eval_matrix    # CI
    python -m scripts.build_eval_matrix --batchwatch          # reports/batchwatch_matrix.{md,csv}

BatchWatch (--batchwatch): one row per (stage, data tag), each the newest child run tagged bw_row in an
experiment named batchwatch-* (app/evals/rows.py). Tags are never combined. A cell with no run says
"pending" (or "skipped") with the exact command that fills it.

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


# ---------- BatchWatch ----------
LABEL = "python -m scripts.label_purchases"
BW_EXPECTED = [  # (bw_row, data tag, command that fills it, why it may be empty)
    ("alert parsing", "real", "python -m scripts.run_alert_evals", "pending"),
    *[(f"purchase reading: {t}", tag, cmd, why) for t in ("bill", "strip", "carton", "pdf_invoice")
      for tag, cmd, why in (("real", f"{LABEL} && python -m scripts.run_purchase_eval", "pending: no real data"),
                            ("synthetic", "python -m scripts.run_purchase_eval --synthetic", "pending"),
                            ("generated", "python -m scripts.run_purchase_eval --generated",
                             "skipped: no data/labels/generated.jsonl yet"))],
    ("purchase reading: strip · whatsapp", "real", f"{LABEL} && python -m scripts.run_purchase_eval",
     "pending: no labelled WhatsApp photos (recompressed, metadata stripped)"),
    ("matching", "planted", "python -m scripts.run_matching_eval", "pending"),
    *[(f"end-to-end: {t}", tag, cmd, why) for t in ("bill", "strip", "all")
      for tag, cmd, why in (("planted", "python -m scripts.run_e2e_eval", "pending"),
                            ("real", f"{LABEL} && python -m scripts.run_e2e_eval --photos data/photos",
                             "pending: no real data"))],
    ("freshness: our delay", "real",
     "python -m scripts.run_matcher --direction alerts && python -m scripts.run_alert_evals",
     "pending: no alerts-direction re-check yet"),
    ("freshness: regulator lag", "real", "python -m scripts.fetch_alerts && python -m scripts.load_alerts && "
     "python -m scripts.run_alert_evals", "pending: no alert list loaded"),
    ("photo-type", "real", "sort photos into data/photos/{bill,strip,carton,other}/ && "
     "python -m scripts.train_photo_type --tag real",
     "pending: no real photos in data/photos/{bill,strip,carton,other}/"),
    ("photo-type", "synthetic", "python -m scripts.synth_photo_types && python -m scripts.train_photo_type", "pending"),
    ("photo-type", "generated", "python -m scripts.train_photo_type --tag generated",
     "skipped: data/photos_synthetic/gemini/ has 26 images and no 'other' class yet"),
]


def fetch_batchwatch() -> dict[tuple[str, str], dict]:
    """{(bw_row, data_tag): run} from every experiment named batchwatch-*; newest run wins."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", DEFAULT_URI))
    exps = [e.experiment_id for e in mlflow.search_experiments(filter_string="name LIKE 'batchwatch-%'")]
    out: dict[tuple[str, str], dict] = {}
    if not exps:
        return out
    runs = mlflow.search_runs(exps, filter_string="tags.level = 'child'", order_by=["attributes.start_time DESC"],
                              output_format="list", max_results=50000)
    for r in runs:
        row, tag = r.data.tags.get("bw_row"), r.data.tags.get("data_tag")
        if row and tag and (row, tag) not in out:
            out[(row, tag)] = {"metrics": r.data.metrics, "params": r.data.params, "run_id": r.info.run_id,
                               "git_sha": r.data.params.get("git_sha", "?"), "split": r.data.tags.get("split", "-")}
    return out


def _rate_keys(metrics: dict) -> list[str]:
    from app.evals.rows import METRIC_LABELS
    keys = [k for k in METRIC_LABELS if k in metrics]
    return keys + sorted(k for k in metrics if f"{k}_lo" in metrics and k not in keys)


def bw_cells(found: dict) -> list[dict]:
    """One dict per matrix row (expected rows first, then any other logged row), long-form metrics included."""
    from app.evals.rows import METRIC_LABELS
    seen, out = set(), []
    from app.evals.rows import ROW_ORDER
    known = {(a, b) for a, b, *_ in BW_EXPECTED}
    base = lambda r: r.split(" · ")[0]          # noqa: E731  "purchase reading: strip · whatsapp" -> its row
    extra = sorted(((r, t) for (r, t) in found if (r, t) not in known and base(r) in ROW_ORDER),  # retired rows stay out
                   key=lambda x: (ROW_ORDER.index(base(x[0])), x[0], x[1]))
    order = BW_EXPECTED + [(r, t, "", "") for r, t in extra]
    for row, tag, cmd, why in order:
        if (row, tag) in seen:
            continue
        seen.add((row, tag))
        src = found.get((row, tag))
        if not src:
            out.append({"row": row, "data_tag": tag, "status": why, "command": cmd, "n": None, "metrics": [],
                        "cost_inr": None, "latency_s": None, "git_sha": "", "run_id": "", "split": ""})
            continue
        m = src["metrics"]
        mets = []
        for k in _rate_keys(m):
            label, scale, digits = METRIC_LABELS.get(k, (k, 1, 3))
            mets.append({"metric": k, "label": label, "value": m[k], "lo": m.get(f"{k}_lo"), "hi": m.get(f"{k}_hi"),
                         "n": int(m.get(f"{k}_n", 0)), "scale": scale, "digits": digits})
        out.append({"row": row, "data_tag": tag, "status": "measured", "command": cmd,
                    "n": max((x["n"] for x in mets), default=None), "metrics": mets, "cost_inr": m.get("cost_inr"),
                    "latency_s": m.get("latency_s"), "git_sha": src["git_sha"], "run_id": src["run_id"],
                    "split": src["split"], "note": src["params"].get("note", "")})
    return out


def _fmt_metric(x: dict) -> str:
    f = f"{{:.{x['digits']}f}}"
    v = f.format(x["value"] * x["scale"])
    ci = (f" [{f.format(x['lo'] * x['scale'])}–{f.format(x['hi'] * x['scale'])}]"
          if x["lo"] is not None and x["hi"] is not None else "")
    return f"{x['label']} {v}{ci} (n={x['n']})"


def bw_markdown(cells: list[dict]) -> str:
    out = ["# BatchWatch evaluation matrix", "",
           "Built by `python -m scripts.build_eval_matrix --batchwatch` from MLflow experiments `batchwatch-*` (newest "
           "child run per row and data tag). Data tags are never averaged together: real, planted (real alert rows "
           "turned into purchases with a known answer), synthetic (drawn images), generated (image-model images). "
           "Brackets: 95% bootstrap interval, 1,000 resamples, fixed seed; n = items in the denominator.", "",
           "| Row | Data tag | largest n | Metrics [95% CI] (n each) | Cost ₹/item | Latency s/item | Git SHA |",
           "|---|---|---:|---|---:|---:|---|"]
    for c in cells:
        if c["status"] != "measured":
            out.append(f"| {c['row']} | {c['data_tag']} | – | {c['status']}: `{c['command']}` | – | – | – |")
            continue
        mets = "<br>".join(_fmt_metric(x) for x in c["metrics"])
        cost = "–" if c["cost_inr"] is None else f"{c['cost_inr']:.2f}"
        lat = "–" if c["latency_s"] is None else f"{c['latency_s']:.3g}"
        out.append(f"| {c['row']} | {c['data_tag']} | {c['n']} | {mets} | {cost} | {lat} | `{c['git_sha'][:12]}` |")
    out += ["", "## Notes", "",
            "- alert parsing: cross-checks between sources (PDF vs portal, parse rates), not accuracy against a gold "
            "label; no hand-labelled gold exists for the lists.",
            "- matching (planted): rows without images, Phase 10 test split, thresholds chosen on validation.",
            "- end-to-end (planted): the same planted rows printed on drawn bills and strips, degraded (blur, rotation, "
            "perspective, glare, JPEG), then Stage 0 → OCR → purchases → matcher. Drawn text: an upper bound for photos.",
            "- false alarms /100 clean: strong or possible matches on purchases that are on no list, per 100 such "
            "purchases. Recall counts a positive once, at its best tier.",
            "- end-to-end outcomes: every positive is caught (strong/possible, in the default queue), needs retake "
            "(Stage 0 rejected the photo and POST /purchases said so) or SILENTLY MISSED (read, stored, nothing said: "
            "the safety number). Weak-only matches count as silently missed: the default queue leaves weak out.",
            "- freshness: our delay = fetch → our re-check of past purchases (per alert row); regulator lag = alert "
            "month → the first fetch that saw it (per month; an upper bound, the lists carry no publication date; "
            "months from the first backfill left out except its newest).",
            "- Cost is 0 everywhere: Stage 2 (paid vision) is off for purchases. Latency: median per item (reading: "
            "per upload; matching: matcher seconds per purchase).",
            "- Run ids per cell: the CSV.", ""]
    return "\n".join(out)


def bw_csv(cells: list[dict], path: Path) -> None:
    cols = ["row", "data_tag", "split", "status", "metric", "value", "lo", "hi", "n", "cost_inr", "latency_s",
            "git_sha", "run_id", "command"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for c in cells:
            base = {k: c.get(k) for k in ("row", "data_tag", "split", "status", "cost_inr", "latency_s", "git_sha",
                                          "run_id", "command")}
            if not c["metrics"]:
                w.writerow(base)
            for x in c["metrics"]:
                w.writerow({**base, **{k: x[k] for k in ("metric", "value", "lo", "hi", "n")}})


def main_batchwatch(out: Path) -> None:
    cells = bw_cells(fetch_batchwatch())
    out.parent.mkdir(parents=True, exist_ok=True)
    md = bw_markdown(cells)
    out.with_suffix(".md").write_text(md)
    bw_csv(cells, out.with_suffix(".csv"))
    print(md)
    print(f"Saved {out}.md, .csv")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--batchwatch", action="store_true", help="the BatchWatch matrix (experiments batchwatch-*)")
    ap.add_argument("--splits", nargs="+", default=["validation", "test"])
    ap.add_argument("--out", type=Path, default=Path("reports/eval_matrix"), help="path stem for .md/.csv/.png")
    args = ap.parse_args()
    if args.batchwatch:
        main_batchwatch(args.out if args.out != Path("reports/eval_matrix") else Path("reports/batchwatch_matrix"))
        return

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
