"""Central configuration.

Every number here is either (a) a data-generation parameter of the synthetic
dataset, or (b) an ASSUMED model parameter of the cooling scenario.
None of them is a measurement from a real server.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
PLOTS_DIR = ROOT / "plots"
RESULTS_DIR = ROOT / "results"

DATA_FILE = DATA_DIR / "server_data.csv"
TRUTH_FILE = DATA_DIR / "ground_truth.csv"

# ---- Synthetic dataset parameters (see data/generate_data.py) -------------
SEED = 42
N_POINTS = 49            # 0 .. 24 h with a 0.5 h step -> 48 intervals (even)
DT_H = 0.5               # sampling step [h]
NOISE_FRAC = 0.02        # 2 % multiplicative Gaussian noise
MISSING_INDEX = 20       # t = 10.0 h  -> power reading removed (NaN)
FAULTY_INDEX = 30        # t = 15.0 h  -> power reading with a known +4 % error
FAULTY_ERROR_FRAC = 0.04

# Noise-free power model used only to GENERATE data:  P(t) [kW]
P_BASE, P_SLOPE, P_AMP, P_PERIOD = 60.0, 0.8, 10.0, 24.0   # kW, kW/h, kW, h

# ---- Quality / decision thresholds (assumptions) ---------------------------
ERROR_TOLERANCE_FRAC = 0.05   # accept a reading if its error <= 5 % of reference

# ---- Cooling scenario (ASSUMED parameters, Newton's law of cooling) --------
#   dT/dt = -k (T - T_AMB),  T(0) = T0     [t in hours, T in deg C]
T0_C = 70.0
T_AMB_C = 22.0
K_PER_H = 0.9
T_SAFE_C = 35.0               # coolant must fall below this value
T_END_H = 6.0                 # simulation window [0, 6] h
