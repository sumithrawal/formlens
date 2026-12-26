"""Data tags and bootstrap intervals for every BatchWatch rate.

Data tags (never averaged across):
  real       photos/rows from the world (WhatsApp photos, the downloaded alert lists)
  planted    real alert rows turned into purchases we know the answer for (Phase 10, 11)
  synthetic  images drawn by scripts/synth_purchases.py or the e2e renderer, with invented contents
  generated  images made by an image model (data/photos_synthetic/, Gemini)

Bootstrap (ch 06 stats): resample the units with replacement 1,000 times (fixed seed), recompute
the rate each time; the 2.5th and 97.5th percentiles are the 95% interval. A unit is whatever is
independent: one image for the e2e eval (the items of one bill share its blur and glare), one
purchase for planted matching. The rate is sum(numerators) / sum(denominators) over the units.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

TAGS = ("real", "planted", "synthetic", "generated")
N_RESAMPLES = 1000
SEED = 11


class MixedTagsError(ValueError):
    """Raised when one number would be computed over rows with different data tags."""


def one_tag(tags: Iterable[str]) -> str:
    """The single data tag of a set of rows; raises if there is none, an unknown one, or more than one."""
    found = set(tags)
    unknown = found - set(TAGS)
    if unknown:
        raise ValueError(f"unknown data tag(s) {sorted(unknown)}; use one of {TAGS}")
    if len(found) != 1:
        raise MixedTagsError(f"refusing to combine data tags {sorted(found)}: report them as separate rows")
    return found.pop()


@dataclass(frozen=True)
class Rate:
    value: float | None
    lo: float | None
    hi: float | None
    n: int                      # denominator (items), shown in every cell
    units: int                  # resampled units (images); equals n when items are independent

    def fmt(self, digits: int = 3, scale: float = 1.0) -> str:
        if self.value is None:
            return f"– (n={self.n})"
        f = f"{{:.{digits}f}}"
        return f"{f.format(self.value * scale)} [{f.format(self.lo * scale)}–{f.format(self.hi * scale)}] (n={self.n})"


def bootstrap_rate(num: Sequence[float], den: Sequence[float] | None = None, *, n_resamples: int = N_RESAMPLES,
                   seed: int = SEED) -> Rate:
    """Ratio-of-sums rate with a percentile bootstrap over units. den=None: every unit counts 1."""
    x = np.asarray(num, dtype=float)
    d = np.ones_like(x) if den is None else np.asarray(den, dtype=float)
    if x.shape != d.shape:
        raise ValueError("num and den must have one entry per unit")
    total = float(d.sum())
    if len(x) == 0 or total == 0:
        return Rate(None, None, None, int(total), len(x))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_resamples, len(x)))
    sx, sd = x[idx].sum(axis=1), d[idx].sum(axis=1)
    boots = np.divide(sx, sd, out=np.full(n_resamples, np.nan), where=sd > 0)
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return Rate(round(float(x.sum() / total), 4), round(float(lo), 4), round(float(hi), 4), int(total), len(x))


def bootstrap_median(values: Sequence[float], *, n_resamples: int = N_RESAMPLES, seed: int = SEED) -> Rate:
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return Rate(None, None, None, 0, 0)
    rng = np.random.default_rng(seed)
    meds = np.median(v[rng.integers(0, len(v), size=(n_resamples, len(v)))], axis=1)
    lo, hi = np.percentile(meds, [2.5, 97.5])
    return Rate(round(float(np.median(v)), 4), round(float(lo), 4), round(float(hi), 4), len(v), len(v))
