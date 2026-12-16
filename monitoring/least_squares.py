"""Member C - Least squares line (Lecture 4)."""
import numpy as np


def line_fit(x, y):
    """Fit y = a + b x. Returns a, b, prediction, residuals, sse."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size != y.size or x.size < 2:
        raise ValueError("need paired values (at least two)")
    if np.any(~np.isfinite(x)) or np.any(~np.isfinite(y)):
        raise ValueError("inputs must be finite (remove NaN first)")
    if np.allclose(x, x[0]):
        raise ValueError("x-values must vary")
    A = np.column_stack((np.ones(x.size), x))
    a, b = np.linalg.lstsq(A, y, rcond=None)[0]
    prediction = a + b * x
    residuals = y - prediction
    return float(a), float(b), prediction, residuals, float(np.sum(residuals ** 2))
