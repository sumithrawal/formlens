"""One BatchWatch matrix row = one MLflow child run in an experiment named batchwatch-*.

Tags:    bw_row (e.g. "matching", "end-to-end: strip"), data_tag (stats.TAGS), split, level=child
Params:  git_sha, plus whatever the eval sets
Metrics: for each rate <m>: <m>, <m>_lo, <m>_hi, <m>_n; and cost_inr, latency_s (medians per item)
scripts/build_eval_matrix.py --batchwatch reads these back; nothing else is a source for the matrix.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.cascade.tracking import Tracker, git_sha
from app.evals.stats import TAGS, Rate

# the order rows appear in the matrix, and the metrics each row shows (key, label, scale, digits)
ROW_ORDER = ["alert parsing", "purchase reading: bill", "purchase reading: strip", "purchase reading: carton",
             "purchase reading: pdf_invoice", "matching", "end-to-end: bill", "end-to-end: strip",
             "end-to-end: carton", "end-to-end: pdf_invoice", "end-to-end: all", "freshness: our delay",
             "freshness: regulator lag", "photo-type"]
METRIC_LABELS = {
    "macro_f1": ("macro F1", 1, 3), "asked_user": ("asked the user", 1, 3), "ece_after": ("ECE after T", 1, 3),
    "silently_missed": ("SILENTLY MISSED", 1, 3), "needs_retake": ("needs retake", 1, 3), "caught": ("caught", 1, 3),
    "pdf_batch_on_portal": ("PDF batch also on portal", 1, 3), "exp_parsed": ("expiry parsed", 1, 3),
    "batch_present": ("batch present", 1, 3),
    "batch_accuracy": ("batch acc", 1, 3), "exp_accuracy": ("exp acc", 1, 3), "product_accuracy": ("product acc", 1, 3),
    "recall_strong": ("recall strong", 1, 3), "recall_possible": ("recall possible", 1, 3),
    "recall_strong_possible": ("recall strong+possible", 1, 3), "recall_any": ("recall any tier", 1, 3),
    "false_alarms_per_100": ("false alarms /100 clean", 100, 2),
    "days_fetch_to_recheck_median": ("days fetch→re-check (median)", 1, 2),
    "regulator_lag_days_median": ("days alert month→first seen (median, upper bound)", 1, 1),
    "rechecked": ("alerts re-checked", 1, 3),
}


@dataclass
class Row:
    bw_row: str
    data_tag: str
    split: str
    rates: dict[str, Rate]
    cost_inr: float | None = None
    latency_s: float | None = None
    params: dict[str, Any] = field(default_factory=dict)
    note: str = ""

    def __post_init__(self) -> None:
        if self.data_tag not in TAGS:
            raise ValueError(f"data_tag must be one of {TAGS}, got {self.data_tag!r}")


def log_rows(experiment: str, script: str, rows: list[Row], parent_params: dict[str, Any], *,
             enabled: bool = True, artifacts: tuple = ()) -> None:
    if not experiment.startswith("batchwatch-"):
        raise ValueError("BatchWatch matrix rows live in experiments named batchwatch-*")
    tr = Tracker(script, enabled=enabled, experiment=experiment)
    if not enabled:
        return
    sha = git_sha()
    with tr.parent(f"{script}", {**parent_params, "git_sha": sha}):
        for r in rows:
            with tr.child("bw", {**r.params, "split": r.split, "git_sha": sha, "note": r.note[:480]},
                          run_name=f"{r.bw_row} [{r.data_tag}]"):
                tr.mlflow.set_tags({"bw_row": r.bw_row, "data_tag": r.data_tag})
                m: dict[str, Any] = {"cost_inr": r.cost_inr, "latency_s": r.latency_s}
                for k, rate in r.rates.items():
                    m.update({k: rate.value, f"{k}_lo": rate.lo, f"{k}_hi": rate.hi, f"{k}_n": rate.n})
                tr.metrics(m)
        tr.artifacts(*artifacts)
