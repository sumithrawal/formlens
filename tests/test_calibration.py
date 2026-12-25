import numpy as np
import pytest

from app.cascade.calibration import Calibrator, expected_calibration_error, reliability_table


def _overconfident(n=2000, seed=0):
    """Raw scores whose true accuracy is raw**2: overconfident everywhere except the ends."""
    rng = np.random.default_rng(seed)
    raw = rng.uniform(0, 1, n)
    return raw, rng.uniform(0, 1, n) < raw ** 2


def test_fit_is_monotonic_bounded_and_reduces_error():
    raw, correct = _overconfident()
    cal = Calibrator.fit(raw, correct)
    probs = cal.many(np.linspace(0, 1, 50))
    assert np.all(np.diff(probs) >= 0)                 # higher raw never means lower probability
    assert probs.min() >= 0 and probs.max() <= 1
    assert cal(0.5) == pytest.approx(0.25, abs=0.08)   # learned the raw**2 shape
    assert expected_calibration_error(cal.many(raw), correct) < expected_calibration_error(raw, correct)


def test_out_of_range_scores_are_clipped():
    raw, correct = _overconfident()
    cal = Calibrator.fit(raw, correct)
    assert cal(-5) == cal(0.0) and cal(5) == cal(1.0)


def test_save_and_load_give_identical_predictions(tmp_path):
    raw, correct = _overconfident()
    cal = Calibrator.fit(raw, correct)
    path = tmp_path / "models" / "cal.pkl"
    cal.save(path)
    grid = np.linspace(0, 1, 21)
    assert np.allclose(Calibrator.load(path).many(grid), cal.many(grid))


def test_fit_needs_matching_data():
    with pytest.raises(ValueError):
        Calibrator.fit([0.5], [True])
    with pytest.raises(ValueError):
        Calibrator.fit([0.1, 0.2], [True])


def test_reliability_table_and_ece():
    conf = [0.05, 0.15, 0.95, 1.0]
    rows = reliability_table(conf, [False, False, True, True])
    assert sum(r["n"] for r in rows) == 4
    assert rows[-1]["n"] == 2                          # 1.0 belongs to the top bucket
    assert expected_calibration_error([1.0, 1.0], [True, True]) == 0.0
    assert expected_calibration_error([1.0, 1.0], [False, False]) == 1.0
