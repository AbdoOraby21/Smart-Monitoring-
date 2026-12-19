"""Members G (Euler) and H (RK4) - ODE solvers (Lecture 8).

Both return the complete trajectory as (t_array, y_array).
"""
import numpy as np


def _check(h, t_end, t0):
    if h <= 0:
        raise ValueError("h must be positive")
    if t_end <= t0:
        raise ValueError("t_end must be greater than t0")
    steps = int(round((t_end - t0) / h))
    if steps < 1 or abs(steps * h - (t_end - t0)) > 1e-9:
        raise ValueError("(t_end - t0) must be a whole multiple of h")
    return steps


def euler_solve(f, t0, y0, h, t_end):
    steps = _check(h, t_end, t0)
    t = t0 + h * np.arange(steps + 1)
    y = np.empty(steps + 1)
    y[0] = y0
    for i in range(steps):
        y[i + 1] = y[i] + h * f(t[i], y[i])
    return t, y


def rk4_solve(f, t0, y0, h, t_end):
    steps = _check(h, t_end, t0)
    t = t0 + h * np.arange(steps + 1)
    y = np.empty(steps + 1)
    y[0] = y0
    for i in range(steps):
        # RK4 uses four slope estimates to update the temperature at each time step.
        k1 = f(t[i], y[i])
        k2 = f(t[i] + h / 2, y[i] + h * k1 / 2)
        k3 = f(t[i] + h / 2, y[i] + h * k2 / 2)
        k4 = f(t[i] + h, y[i] + h * k3)
        y[i + 1] = y[i] + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return t, y