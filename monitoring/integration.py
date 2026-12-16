"""Member F - Numerical integration (Lecture 7). Hand-written, NumPy only."""
import numpy as np


def _check(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size != y.size or x.size < 2:
        raise ValueError("x and y must be paired (at least two points)")
    if np.any(~np.isfinite(y)) or np.any(~np.isfinite(x)):
        raise ValueError("inputs must be finite (remove NaN first)")
    h = np.diff(x)
    if np.any(h <= 0):
        raise ValueError("x must be strictly increasing")
    return x, y, h


def trapz(x, y):
    """Composite trapezoidal rule (works for non-uniform spacing)."""
    x, y, h = _check(x, y)
    return float(np.sum(h * (y[:-1] + y[1:]) / 2))


def simpson(x, y):
    """Composite Simpson 1/3: equal spacing and an EVEN number of intervals."""
    x, y, h = _check(x, y)
    if not np.allclose(h, h[0]):
        raise ValueError("Simpson needs equally spaced x values")
    n = x.size - 1
    if n % 2 != 0:
        raise ValueError(f"Simpson needs an even number of intervals, got {n}")
    return float(h[0] / 3 * (y[0] + y[-1] + 4 * np.sum(y[1:-1:2]) + 2 * np.sum(y[2:-1:2])))
