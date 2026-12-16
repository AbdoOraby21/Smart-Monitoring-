"""Runs every module on the project data and returns one results dictionary.

Used by main.py (console + results.json) and by generate_plots.py, so the plots,
the report and the presentation all come from the same computed numbers.
"""
import math
from decimal import Decimal, getcontext

import numpy as np

from . import config as C
from . import scenario as S
from .data_io import load_data, load_truth, fill_missing
from .error_analysis import report_error
from .interpolation import interpolate
from .least_squares import line_fit
from .root_finding import bisection, newton
from .finite_differences import (forward_diff, backward_diff, central_diff,
                                 second_central_diff)
from .integration import trapz, simpson
from .ode_solvers import euler_solve, rk4_solve


# ---------------------------------------------------------------- helpers
def fd_error_split(x=1.0, hs=None):
    """Central-difference error study on the cooling curve at t = x.

    total      = |FD_double(h) - f'(x)|
    truncation = |FD_exactarithmetic(h) - f'(x)|   (60-digit Decimal evaluation)
    rounding   = |FD_double(h) - FD_exactarithmetic(h)|
    """
    getcontext().prec = 60
    hs = hs if hs is not None else 10.0 ** (-np.arange(1, 16, 0.5))
    exact = S.cooling_exact_derivative(x)
    D = Decimal
    amb, dT, k = D(C.T_AMB_C), D(C.T0_C) - D(C.T_AMB_C), D(C.K_PER_H)

    exact_dec = -k * dT * (-k * D(x)).exp()          # exact derivative in 60-digit arithmetic

    def f_dec(tt):
        return amb + dT * (-k * tt).exp()

    rows = []
    for h in hs:
        fd = central_diff(S.cooling_exact, x, h)
        xd, hd = D(x), D(float(h))
        fd_ex = (f_dec(xd + hd) - f_dec(xd - hd)) / (2 * hd)
        rows.append({"h": float(h), "total": abs(fd - exact),
                     "truncation": float(abs(fd_ex - exact_dec)),
                     "rounding": abs(fd - float(fd_ex))})
    return rows


def _root_problem():
    f = lambda t: S.cooling_exact(t) - C.T_SAFE_C
    df = S.cooling_exact_derivative
    return f, df


def _ode_runs():
    runs = {}
    for name, solver in (("Euler", euler_solve), ("RK4", rk4_solve)):
        for h in (0.5, 0.1):
            t, y = solver(S.cooling_rhs, 0.0, C.T0_C, h, C.T_END_H)
            exact = np.array([S.cooling_exact(x) for x in t])
            runs[(name, h)] = {"t": t, "T": y, "exact": exact, "err": np.abs(y - exact)}
    return runs


# ------------------------------------------------------------- main entry
def run_all():
    raw = load_data()
    truth = load_truth()
    t, P_raw, Temp = raw["time_h"], raw["power_kW"], raw["temp_C"]
    P_true = truth["power_true_kW"]
    R = {"n_points": int(t.size), "dt_h": float(t[1] - t[0])}

    # ---- A: error analysis -------------------------------------------------
    i = C.FAULTY_INDEX
    tol = C.ERROR_TOLERANCE_FRAC * P_true[i]
    R["A_faulty"] = {"t": float(t[i]), "reference": float(P_true[i]), "reading": float(P_raw[i]),
                     "tolerance_kW": float(tol), **report_error(float(P_true[i]), float(P_raw[i]), float(tol))}
    j = C.FAULTY_INDEX - 1                      # an ordinary (noisy) neighbour reading
    R["A_normal"] = {"t": float(t[j]), "reference": float(P_true[j]), "reading": float(P_raw[j]),
                     **report_error(float(P_true[j]), float(P_raw[j]), float(C.ERROR_TOLERANCE_FRAC * P_true[j]))}
    R["A_zero_ref"] = report_error(0.0, 0.5, 1.0)

    # ---- B: interpolation / extrapolation ---------------------------------
    good = ~np.isnan(P_raw)
    m = C.MISSING_INDEX
    val, kind = interpolate(t[good], P_raw[good], float(t[m]))
    R["B_interp"] = {"t": float(t[m]), "kind": kind, "estimate": val, "truth": float(P_true[m]),
                     "left": (float(t[m - 1]), float(P_raw[m - 1])),
                     "right": (float(t[m + 1]), float(P_raw[m + 1])),
                     **report_error(float(P_true[m]), val, 1.0)}
    t_ext = 26.0
    ve, ke = interpolate(t[good], P_raw[good], t_ext)
    R["B_extrap"] = {"t": t_ext, "kind": ke, "estimate": ve, "truth": S.power_true(t_ext),
                     **report_error(S.power_true(t_ext), ve, 1.0)}

    P_clean, filled = fill_missing(t, P_raw)
    R["filled_indices"] = filled

    # ---- C: least squares --------------------------------------------------
    a, b, pred, res, sse = line_fit(t, P_clean)
    p26 = a + b * t_ext
    R["C_fit"] = {"a": a, "b": b, "sse": sse, "rms_residual": float(math.sqrt(sse / t.size)),
                  "max_abs_residual": float(np.max(np.abs(res))), "t_ext": t_ext,
                  "pred_ext": p26, "truth_ext": S.power_true(t_ext),
                  **{f"ext_{k}": v for k, v in report_error(S.power_true(t_ext), p26, 1.0).items()}}

    # ---- D: root finding ---------------------------------------------------
    f, df = _root_problem()
    t_star = S.safe_crossing_time_exact()
    rb, hb, okb = bisection(f, 0.0, C.T_END_H, tol=1e-8)
    rn, hn, okn = newton(f, df, 0.0, tol=1e-8)
    R["D_root"] = {"t_star_exact": t_star, "T_safe": C.T_SAFE_C,
                   "bisection": {"root": rb, "iters": len(hb), "converged": okb,
                                 "abs_err": abs(rb - t_star), "residual": hb[-1][2], "f_evals": len(hb) + 2},
                   "newton": {"root": rn, "iters": len(hn) - 1, "converged": okn,
                              "abs_err": abs(rn - t_star), "residual": hn[-1][2], "f_evals": 2 * len(hn)},
                   "hist_bisection": [list(r) for r in hb], "hist_newton": [list(r) for r in hn]}
    try:
        bisection(f, 3.0, 6.0)
        R["D_bad_interval"] = "no error raised (unexpected)"
    except ValueError as e:
        R["D_bad_interval"] = str(e)

    # ---- E: finite differences --------------------------------------------
    x0 = 1.0
    ex1, ex2 = S.cooling_exact_derivative(x0), S.cooling_exact_second_derivative(x0)
    tab = []
    for h in (1e-1, 1e-5, 1e-12):
        row = {"h": h}
        for nm, fn in (("forward", forward_diff), ("backward", backward_diff), ("central", central_diff)):
            v = fn(S.cooling_exact, x0, h)
            row[nm] = v
            row[nm + "_err"] = abs(v - ex1)
        v2 = second_central_diff(S.cooling_exact, x0, h)
        row["second"], row["second_err"] = v2, abs(v2 - ex2)
        tab.append(row)
    R["E_table"] = {"x0": x0, "exact_first": ex1, "exact_second": ex2, "rows": tab}
    sweep = fd_error_split(x0)
    best = min(sweep, key=lambda r: r["total"])
    R["E_sweep"] = sweep
    R["E_best"] = {"h": best["h"], "total": best["total"],
                   "truncation": best["truncation"], "rounding": best["rounding"]}
    k = 24                                                   # interior reading t = 12 h
    dP = central_diff(lambda tt: float(np.interp(tt, t, P_clean)), float(t[k]), float(C.DT_H))
    R["E_data"] = {"t": float(t[k]), "central_rate": dP, "true_rate": S.power_true_derivative(float(t[k])),
                   "forward_t0": float((P_clean[1] - P_clean[0]) / C.DT_H),
                   "true_rate_t0": S.power_true_derivative(0.0),
                   "backward_tend": float((P_clean[-1] - P_clean[-2]) / C.DT_H),
                   "true_rate_tend": S.power_true_derivative(float(t[-1]))}
    try:
        central_diff(S.cooling_exact, 1.0, 0.0)
    except ValueError as e:
        R["E_bad_h"] = str(e)

    # ---- F: integration ----------------------------------------------------
    E_ex = S.energy_true(float(t[-1]))
    tr, si = trapz(t, P_clean), simpson(t, P_clean)
    tr2, si2 = trapz(t[::2], P_clean[::2]), simpson(t[::2], P_clean[::2])
    trn, sin_ = trapz(t, P_true), simpson(t, P_true)          # noise-free samples
    trn2, sin2 = trapz(t[::2], P_true[::2]), simpson(t[::2], P_true[::2])
    R["F_energy"] = {"exact": E_ex, "trapz": tr, "simpson": si, "trapz_h1": tr2, "simpson_h1": si2,
                     "trapz_clean": trn, "simpson_clean": sin_, "trapz_clean_h1": trn2,
                     "simpson_clean_h1": sin2, "mean_power": E_ex / float(t[-1])}
    nw = 24                                                   # window 0-12 h (24 intervals)
    R["F_window"] = {"t_end": float(t[nw]), "exact": S.energy_true(float(t[nw])),
                     "trapz": trapz(t[:nw + 1], P_true[:nw + 1]),
                     "simpson": simpson(t[:nw + 1], P_true[:nw + 1])}
    try:
        simpson(t[:-1], P_clean[:-1])                        # 47 intervals
    except ValueError as e:
        R["F_odd"] = str(e)

    # ---- G / H: ODE ----------------------------------------------------------
    runs = _ode_runs()
    ode = {}
    for (name, h), r in runs.items():
        idx15 = int(round(1.5 / h))
        Tr, tr_ = r["T"][::-1], r["t"][::-1]               # T decreases -> reverse so x increases
        t_cross, _ = interpolate(Tr, tr_, C.T_SAFE_C)
        ode[f"{name}_{h}"] = {"method": name, "t_cross": float(t_cross),
                              "cross_err": float(abs(t_cross - S.safe_crossing_time_exact())), "h": h, "steps": len(r["t"]) - 1,
                              "f_evals": (len(r["t"]) - 1) * (1 if name == "Euler" else 4),
                              "T_end": float(r["T"][-1]), "err_end": float(r["err"][-1]),
                              "max_err": float(np.max(r["err"])),
                              "T_1p5": float(r["T"][idx15]), "err_1p5": float(r["err"][idx15]),
                              "T_exact_1p5": S.cooling_exact(1.5), "T_exact_end": S.cooling_exact(C.T_END_H)}
    R["ODE"] = ode
    try:
        euler_solve(S.cooling_rhs, 0.0, C.T0_C, 0.0, 1.0)
    except ValueError as e:
        R["ODE_bad_h"] = str(e)
    big_t, big_y = euler_solve(S.cooling_rhs, 0.0, C.T0_C, 2.5, 5.0)   # k*h = 2.25 > 2: unstable
    R["ODE_unstable"] = {"h": 2.5, "k_h": C.K_PER_H * 2.5, "T": [float(v) for v in big_y]}

    R["_arrays"] = {"t": t, "P_raw": P_raw, "P_clean": P_clean, "P_true": P_true, "Temp": Temp,
                    "pred": pred, "res": res, "runs": runs}
    return R
