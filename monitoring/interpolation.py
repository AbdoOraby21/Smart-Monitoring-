"""Member B - Linear interpolation / extrapolation (Lecture 3)."""
import numpy as np


def interpolate(xs, ys, x):
    """Piecewise-linear estimate at x.

    Returns (value, kind) where kind is 'interpolation' (x inside
    [xs[0], xs[-1]]) or 'extrapolation' (the nearest end segment is extended).
    Raises ValueError for repeated/unsorted x or fewer than 2 points.
    """
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    if xs.size != ys.size or xs.size < 2:
        raise ValueError("need at least two paired values")
    if np.any(np.diff(xs) == 0):
        raise ValueError("x-values must be distinct (repeated x found)")
    if np.any(np.diff(xs) < 0):
        raise ValueError("x-values must be sorted increasingly")
    if np.any(~np.isfinite(xs)) or np.any(~np.isfinite(ys)) or not np.isfinite(x):
        raise ValueError("inputs must be finite")
    kind = "interpolation" if xs[0] <= x <= xs[-1] else "extrapolation"
    i = int(np.clip(np.searchsorted(xs, x, side="right") - 1, 0, xs.size - 2))
    x0, x1, y0, y1 = xs[i], xs[i + 1], ys[i], ys[i + 1]
    t = (x - x0) / (x1 - x0)
    return float((1 - t) * y0 + t * y1), kind
