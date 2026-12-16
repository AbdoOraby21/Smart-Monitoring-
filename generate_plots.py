"""Generate the four report figures into plots/ (PNG + PDF, 300 DPI).

Run:  python generate_plots.py
All numbers come from monitoring.analysis.run_all(), i.e. from the project modules.
"""
import sys

import matplotlib
matplotlib.use("Agg")                      # no display needed
import matplotlib.pyplot as plt
import numpy as np

from monitoring import config as C
from monitoring import scenario as S
from monitoring.analysis import run_all

DPI = 300
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3, "legend.fontsize": 8.5})


def save(fig, name):
    C.PLOTS_DIR.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(C.PLOTS_DIR / f"{name}.{ext}", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return [f"{name}.png", f"{name}.pdf"]


def plot1(R):
    A = R["_arrays"]
    t, P_raw, P_clean = A["t"], A["P_raw"], A["P_clean"]
    c, bi, be = R["C_fit"], R["B_interp"], R["B_extrap"]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(t, P_raw, "o", ms=4, color="#1f77b4", label="Raw data (measured)")
    tt = np.linspace(0, 27, 200)
    ax.plot(tt, c["a"] + c["b"] * tt, "-", color="#d62728", lw=1.8,
            label=f"Least-squares trend: P = {c['a']:.2f} + {c['b']:.3f} t")
    ax.plot(bi["t"], bi["estimate"], "s", ms=9, color="#2ca02c",
            label=f"Linear interpolation @ t={bi['t']:.1f} h: {bi['estimate']:.2f} kW")
    ax.plot(be["t"], be["estimate"], "^", ms=9, color="#ff7f0e",
            label=f"Linear extrapolation @ t={be['t']:.0f} h: {be['estimate']:.2f} kW")
    ax.plot(be["t"], c["pred_ext"], "v", ms=9, color="#9467bd",
            label=f"Least-squares extrapolation @ t={be['t']:.0f} h: {c['pred_ext']:.2f} kW")
    ax.plot(t, A["P_true"], "--", color="gray", lw=1, label="Noise-free model (validation only)")
    ax.axvspan(t[-1], 27, color="orange", alpha=0.08, label="Extrapolation region (outside data)")
    ax.axvline(t[-1], color="orange", ls=":", lw=1)
    ax.set_xlabel("Time t (h)")
    ax.set_ylabel("Power consumption P(t) (kW)")
    ax.set_title("Plot 1: Raw data, interpolation, extrapolation and least-squares trend")
    ax.legend(loc="upper left")
    return save(fig, "plot1_data_interpolation_least_squares")


def plot2(R):
    D = R["D_root"]
    hb, hn = np.array(D["hist_bisection"]), np.array(D["hist_newton"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2))
    a1.plot(hb[:, 0], hb[:, 1], "o-", ms=3.5, color="#1f77b4", label="Bisection")
    a1.plot(hn[:, 0], hn[:, 1], "s-", ms=5, color="#d62728", label="Newton-Raphson (x0 = 0)")
    a1.axhline(D["t_star_exact"], color="k", ls="--", lw=1, label=f"Exact root t* = {D['t_star_exact']:.6f} h")
    a1.set_xlabel("Iteration k"); a1.set_ylabel("Approximate root t_k (h)")
    a1.set_title("Root estimate vs iteration"); a1.legend()
    floor = 1e-17                                   # a residual of exactly 0 cannot be drawn on a log axis
    a2.semilogy(hb[:, 0], np.maximum(hb[:, 2], floor), "o-", ms=3.5, color="#1f77b4", label="Bisection")
    a2.semilogy(hn[:, 0], np.maximum(hn[:, 2], floor), "s-", ms=5, color="#d62728", label="Newton-Raphson")
    a2.axhline(1e-8, color="gray", ls=":", label="Tolerance 1e-8")
    a2.set_xlabel("Iteration k"); a2.set_ylabel(r"Absolute residual |T(t_k) - T_safe| (°C)")
    a2.set_title("Absolute residual vs iteration (log scale)"); a2.legend()
    fig.suptitle(f"Plot 2: Root-finding convergence for T(t) = {C.T_SAFE_C:.0f} °C "
                 "(residuals of exactly 0 are drawn at 1e-17)", y=1.02, fontsize=10.5)
    return save(fig, "plot2_root_finding_convergence")


def plot3(R):
    sw = R["E_sweep"]
    h = np.array([r["h"] for r in sw])
    tot, tr, ro = (np.array([r[k] for r in sw]) for k in ("total", "truncation", "rounding"))
    b = R["E_best"]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.loglog(h, tot, "o-", ms=4, color="k", lw=1.6, label="Total absolute error |FD - f'|")
    ax.loglog(h, np.maximum(tr, 1e-30), "--", color="#1f77b4", lw=1.5, label="Truncation error (60-digit arithmetic)")
    ax.loglog(h, np.maximum(ro, 1e-30), ":", color="#d62728", lw=1.8, label="Rounding error (double - 60-digit)")
    ax.axvline(b["h"], color="green", ls="-.", lw=1.2,
               label=f"Minimum total error: h = {b['h']:.1e}, error = {b['total']:.1e}")
    ax.set_xlabel("Step size h (h)"); ax.set_ylabel(r"Absolute error in dT/dt (°C/h)")
    ax.set_title("Plot 3: Central difference on T(t) at t = 1 h: truncation vs rounding error")
    ax.set_ylim(1e-30, 1e2); ax.legend(loc="lower left"); ax.invert_xaxis()
    return save(fig, "plot3_finite_difference_error")


def plot4(R):
    runs = R["_arrays"]["runs"]
    style = {("Euler", 0.5): ("#d62728", "--", "o"), ("Euler", 0.1): ("#ff7f0e", "--", "."),
             ("RK4", 0.5): ("#1f77b4", "-.", "s"), ("RK4", 0.1): ("#2ca02c", "-", "^")}
    tt = np.linspace(0, C.T_END_H, 400)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 7.2), sharex=True,
                                 gridspec_kw={"height_ratios": [1.5, 1]})
    a1.plot(tt, [S.cooling_exact(x) for x in tt], "k-", lw=2.2, label="Exact solution", zorder=1)
    for key, (col, ls, mk) in style.items():
        r = runs[key]
        a1.plot(r["t"], r["T"], ls=ls, marker=mk, ms=4, color=col, lw=1.3, label=f"{key[0]}, h = {key[1]}")
        a2.semilogy(r["t"][1:], r["err"][1:], ls=ls, marker=mk, ms=4, color=col, label=f"{key[0]}, h = {key[1]}")
    a1.axhline(C.T_SAFE_C, color="gray", ls=":", label=f"Safe limit {C.T_SAFE_C:.0f} °C")
    a1.set_ylabel("Cooling temperature T(t) (°C)")
    a1.set_title(f"Plot 4: Euler vs RK4 for dT/dt = -k (T - T_amb), k = {C.K_PER_H} 1/h (assumed parameters)")
    a1.legend(ncol=2)
    a2.set_xlabel("Time t (h)"); a2.set_ylabel("Absolute error |T_num - T_exact| (°C)")
    a2.set_title("Error with respect to the exact solution (log scale)"); a2.set_ylim(top=1e3); a2.legend(ncol=2, loc="upper right")
    return save(fig, "plot4_ode_cooling_comparison")


def main():
    try:
        R = run_all()
    except (FileNotFoundError, ValueError) as e:
        print(f"ERROR: {e}")
        return 1
    files = []
    for fn in (plot1, plot2, plot3, plot4):
        files += fn(R)
    print("Saved to", C.PLOTS_DIR)
    for f in files:
        print("  ", f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
