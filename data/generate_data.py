"""Generate the synthetic dataset (reproducible, fixed seed).

Outputs
  data/server_data.csv   raw file: time_h, power_kW, temp_C  (NaN = empty cell)
  data/ground_truth.csv  noise-free values, used ONLY for validation

Run:  python data/generate_data.py
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from monitoring import config as C            # noqa: E402
from monitoring.scenario import power_true    # noqa: E402


def main():
    rng = np.random.default_rng(C.SEED)
    t = C.DT_H * np.arange(C.N_POINTS)
    p_true = np.array([power_true(x) for x in t])
    temp_true = 25.0 + 0.12 * (p_true - 60.0)            # coolant loop temperature [C]

    p = p_true * (1 + C.NOISE_FRAC * rng.standard_normal(t.size))
    temp = temp_true * (1 + C.NOISE_FRAC * rng.standard_normal(t.size))
    p[C.FAULTY_INDEX] = p_true[C.FAULTY_INDEX] * (1 + C.FAULTY_ERROR_FRAC)   # known +4 % error

    with open(C.DATA_FILE, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["time_h", "power_kW", "temp_C"])
        for i in range(t.size):
            pv = "" if i == C.MISSING_INDEX else f"{p[i]:.4f}"
            w.writerow([f"{t[i]:.1f}", pv, f"{temp[i]:.4f}"])

    with open(C.TRUTH_FILE, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["time_h", "power_true_kW", "temp_true_C"])
        for i in range(t.size):
            w.writerow([f"{t[i]:.1f}", f"{p_true[i]:.6f}", f"{temp_true[i]:.6f}"])
    print(f"wrote {C.DATA_FILE} and {C.TRUTH_FILE} ({t.size} rows)")


if __name__ == "__main__":
    main()
