"""Run the whole monitoring pipeline: python main.py"""
import json
import sys

from monitoring import config as C
from monitoring.analysis import run_all


def fmt(v, n=4):
    return "None" if v is None else f"{v:.{n}f}"
    


def main():
    try:
        R = run_all()
    except (FileNotFoundError, ValueError) as e:
        print(f"ERROR: {e}")
        return 1
    print("=" * 70)
    print("CSC4104 - Intelligent Monitoring System: From Raw Data to Decision")
    print("=" * 70)
    print(f"Data: {R['n_points']} readings, step {R['dt_h']} h, missing filled at idx {R['filled_indices']}")

    a = R["A_faulty"]
    print(f"\n[A] Error report (t={a['t']} h): reference={fmt(a['reference'])} kW, reading={fmt(a['reading'])} kW")
    print(f"    abs={fmt(a['absolute'])} kW  rel={fmt(a['relative'],5)}  percent={fmt(a['percent'],3)} %  "
          f"tol={fmt(a['tolerance_kW'])} kW  ->  {'ACCEPTED' if a['passed'] else 'REJECTED'}")

    b = R["B_interp"]; e = R["B_extrap"]
    print(f"\n[B] {b['kind']} at t={b['t']} h: {fmt(b['estimate'])} kW (truth {fmt(b['truth'])}, abs err {fmt(b['absolute'])} kW)")
    print(f"    {e['kind']} at t={e['t']} h: {fmt(e['estimate'])} kW (truth {fmt(e['truth'])}, abs err {fmt(e['absolute'])} kW)")

    c = R["C_fit"]
    print(f"\n[C] P(t) ~ {fmt(c['a'])} + {fmt(c['b'])} t   (kW, t in h)  SSE={fmt(c['sse'],2)} kW^2  RMS={fmt(c['rms_residual'],3)} kW")
    print(f"    extrapolation t={c['t_ext']} h: {fmt(c['pred_ext'])} kW (truth {fmt(c['truth_ext'])}, abs err {fmt(c['ext_absolute'])} kW)")

    d = R["D_root"]
    print(f"\n[D] T(t)={d['T_safe']} C  exact t*={fmt(d['t_star_exact'],8)} h")
    for nm in ("bisection", "newton"):
        r = d[nm]
        print(f"    {nm:9s}: root={fmt(r['root'],8)}  iters={r['iters']}  |f|={r['residual']:.2e}  abs err={r['abs_err']:.2e}")
    print(f"    invalid interval -> {R['D_bad_interval']}")

    t = R["E_table"]
    print(f"\n[E] d/dt of cooling curve at t={t['x0']} h, exact={fmt(t['exact_first'],6)} C/h")
    for r in t["rows"]:
        print(f"    h={r['h']:.0e}: fwd err={r['forward_err']:.2e} bwd err={r['backward_err']:.2e} "
              f"central err={r['central_err']:.2e} second err={r['second_err']:.2e}")
    bb = R["E_best"]
    print(f"    best h in sweep = {bb['h']:.2e}  (total {bb['total']:.2e}, trunc {bb['truncation']:.2e}, round {bb['rounding']:.2e})")
    ed = R["E_data"]
    print(f"    dP/dt from data at t={ed['t']} h: {fmt(ed['central_rate'])} kW/h (true {fmt(ed['true_rate'])})")

    f = R["F_energy"]
    print(f"\n[F] Energy 0-24 h: trapz={fmt(f['trapz'],3)} simpson={fmt(f['simpson'],3)} exact={fmt(f['exact'],3)} kWh")
    print(f"    odd intervals -> {R['F_odd']}")

    print("\n[G/H] Cooling ODE, T(1.5 h) exact =", fmt(R["ODE"]["Euler_0.5"]["T_exact_1p5"], 3), "C")
    for k, o in R["ODE"].items():
        print(f"    {o['method']:5s} h={o['h']}: steps={o['steps']:3d} f_evals={o['f_evals']:3d} "
              f"T(1.5)={fmt(o['T_1p5'],3)}  max err={o['max_err']:.3e} C  t_cross({C.T_SAFE_C} C)={fmt(o['t_cross'],3)} h")

    C.RESULTS_DIR.mkdir(exist_ok=True)
    out = {k: v for k, v in R.items() if k != "_arrays"}
    with open(C.RESULTS_DIR / "results.json", "w") as fh:
        json.dump(out, fh, indent=2, default=float)
    print(f"\nSaved {C.RESULTS_DIR / 'results.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
