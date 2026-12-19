"""Member C - Stage 3: Global Trend Modeling via Least Squares (Lecture 4).

This module fits a straight-line model P(t) = a + b * t to paired observations
by minimizing the Sum of Squared Errors (SSE):

    S(a, b) = sum((y_i - (a + b * x_i)) ** 2)

Mathematically, setting the partial derivatives of S(a, b) with respect to
a and b to zero yields the normal equations:

    a * n + b * sum(x_i)        = sum(y_i)
    a * sum(x_i) + b * sum(x_i^2) = sum(x_i * y_i)

The implementation constructs the design matrix A = [1, x] and solves the
equivalent linear least-squares problem using ``numpy.linalg.lstsq``.
"""
import numpy as np


def line_fit(x, y):
    """Fit a linear least-squares trend line y = a + b * x to paired data.

    Parameters
    ----------
    x : array_like
        Independent variable values (e.g., time readings in hours).
        Must contain at least two distinct finite values.
    y : array_like
        Dependent variable values (e.g., power readings in kW).
        Must have the same length as ``x`` and contain only finite values.

    Returns
    -------
    tuple[float, float, np.ndarray, np.ndarray, float]
        A 5-tuple containing:
        - a (float): Fitted intercept at x = 0.
        - b (float): Fitted linear slope.
        - prediction (np.ndarray): Fitted values y_hat = a + b * x.
        - residuals (np.ndarray): Pointwise errors e = y - y_hat.
        - sse (float): Sum of Squared Errors, sum(e ** 2).

    Raises
    ------
    ValueError
        If ``x`` and ``y`` have different sizes, fewer than two points,
        non-finite entries (NaN or inf), or constant ``x`` values
        (vertical line with an undefined slope).
    """
    # Convert inputs to 1D-compatible floating-point NumPy arrays.
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    # Ensure paired observations with at least two points to define a line.
    if x.size != y.size or x.size < 2:
        raise ValueError("need paired values (at least two)")

    # Reject NaN and infinite values before solving the linear system.
    if np.any(~np.isfinite(x)) or np.any(~np.isfinite(y)):
        raise ValueError("inputs must be finite (remove NaN first)")

    # Prevent singular/vertical line cases where x does not vary.
    if np.allclose(x, x[0]):
        raise ValueError("x-values must vary")

    # Build the design matrix A = [1, x] for the linear model y = a * 1 + b * x.
    A = np.column_stack((np.ones(x.size), x))

    # Solve min ||A @ [a, b]^T - y||_2 via NumPy's least-squares solver.
    a, b = np.linalg.lstsq(A, y, rcond=None)[0]

    # Compute fitted values, residuals (y - y_hat), and total SSE.
    prediction = a + b * x
    residuals = y - prediction
    sse = float(np.sum(residuals ** 2))

    return float(a), float(b), prediction, residuals, sse
