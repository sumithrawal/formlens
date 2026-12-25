"""Turn a stage's raw score into "probability this value is correct" (isotonic regression)."""
from __future__ import annotations

import json
import pickle
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import sklearn
from sklearn.isotonic import IsotonicRegression


class Calibrator:
    """Monotonic map raw -> P(correct), learned from (raw score, was it correct) pairs.

    Isotonic regression fits the best non-decreasing step function: a higher raw score
    never gets a lower probability, but no curve shape is assumed.
    """

    def __init__(self, model: IsotonicRegression) -> None:
        self.model = model

    @classmethod
    def fit(cls, raw: Sequence[float], correct: Sequence[bool]) -> Calibrator:
        if len(raw) != len(correct) or len(raw) < 2:
            raise ValueError("need at least two (raw, correct) pairs of equal length")
        model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        model.fit(np.asarray(raw, dtype=float), np.asarray(correct, dtype=float))
        return cls(model)

    def __call__(self, raw: float) -> float:
        return float(self.model.predict([raw])[0])

    def many(self, raw: Sequence[float]) -> np.ndarray:
        return self.model.predict(np.asarray(raw, dtype=float))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"model": self.model, "sklearn": sklearn.__version__}, f)

    @classmethod
    def load(cls, path: str | Path) -> Calibrator:
        """Only load files you made: unpickling runs code from the file."""
        with open(path, "rb") as f:
            return cls(pickle.load(f)["model"])



class PointsCalibrator:
    """A fitted isotonic map stored as plain numbers (JSON, no pickle, no scikit-learn).

    IsotonicRegression(out_of_bounds="clip") predicts by straight-line interpolation between its
    fitted points and holds the end values outside them; np.interp does exactly that. Used for
    the committed CI fixtures, where loading a pickle would mean running code from a file.
    """

    def __init__(self, x: Sequence[float], y: Sequence[float]) -> None:
        if len(x) != len(y) or not len(x):
            raise ValueError("need matching, non-empty x and y")
        self.x, self.y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)

    @classmethod
    def from_calibrator(cls, cal: Calibrator) -> PointsCalibrator:
        return cls(cal.model.X_thresholds_, cal.model.y_thresholds_)

    def __call__(self, raw: float) -> float:
        return float(np.interp(raw, self.x, self.y))

    def many(self, raw: Sequence[float]) -> np.ndarray:
        return np.interp(np.asarray(raw, dtype=float), self.x, self.y)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({"x": self.x.tolist(), "y": self.y.tolist()}) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> PointsCalibrator:
        d = json.loads(Path(path).read_text())
        return cls(d["x"], d["y"])


def reliability_table(conf: Sequence[float], correct: Sequence[bool], bins: int = 10) -> list[dict]:
    """Bucket by confidence; a calibrated score has mean confidence ≈ accuracy in each bucket."""
    c = np.asarray(conf, dtype=float)
    y = np.asarray(correct, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(c, edges[1:-1]), 0, bins - 1)   # 1.0 falls in the last bucket
    rows = []
    for b in range(bins):
        mask = idx == b
        n = int(mask.sum())
        rows.append({"lo": edges[b], "hi": edges[b + 1], "n": n,
                     "mean_conf": float(c[mask].mean()) if n else None,
                     "accuracy": float(y[mask].mean()) if n else None})
    return rows


def expected_calibration_error(conf: Sequence[float], correct: Sequence[bool], bins: int = 10) -> float:
    """Average |confidence - accuracy| over buckets, weighted by bucket size. 0 = perfect."""
    rows = reliability_table(conf, correct, bins)
    total = sum(r["n"] for r in rows)
    return sum(r["n"] * abs(r["mean_conf"] - r["accuracy"]) for r in rows if r["n"]) / max(1, total)


def format_table(rows: list[dict]) -> str:
    lines = ["  confidence    n   mean_conf  accuracy"]
    for r in rows:
        if r["n"]:
            lines.append(f"  {r['lo']:.1f}-{r['hi']:.1f}  {r['n']:5d}     {r['mean_conf']:.2f}      {r['accuracy']:.2f}")
    return "\n".join(lines)
