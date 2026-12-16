"""Data loading, validation and cleaning (Member A / H)."""
import csv
import numpy as np
from . import config as C
from .interpolation import interpolate


def _read(path, cols):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = {c: np.array([float(r[c]) if r[c].strip() != "" else np.nan for r in rows]) for c in cols}
    return out


def load_data(path=None):
    """Return dict with time_h, power_kW (may contain NaN), temp_C. Validates the file."""
    path = path or C.DATA_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run: python data/generate_data.py")
    d = _read(path, ["time_h", "power_kW", "temp_C"])
    t = d["time_h"]
    if t.size < 40:
        raise ValueError("dataset needs at least 40 readings")
    if not np.allclose(np.diff(t), np.diff(t)[0]):
        raise ValueError("time axis must be uniformly spaced")
    return d


def load_truth(path=None):
    path = path or C.TRUTH_FILE
    return _read(path, ["time_h", "power_true_kW", "temp_true_C"])


def fill_missing(t, y):
    """Fill NaN entries by linear interpolation from the valid neighbours.

    Returns (clean_y, filled_indices). Interior gaps only; a gap at either end
    would need extrapolation and is rejected.
    """
    y = np.asarray(y, dtype=float).copy()
    bad = np.where(np.isnan(y))[0]
    if bad.size == 0:
        return y, []
    if bad[0] == 0 or bad[-1] == y.size - 1:
        raise ValueError("missing value at the boundary: would need extrapolation")
    good = ~np.isnan(y)
    for i in bad:
        y[i], kind = interpolate(t[good], y[good], t[i])
        assert kind == "interpolation"
    return y, [int(i) for i in bad]
