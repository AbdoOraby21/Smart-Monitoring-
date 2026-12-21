# Intelligent Monitoring System: From Raw Data to Decision

A team project for **CSC4104 – Numerical Methods** (Assiut University – Faculty of Science – Department of Mathematics).  
A Python tool that takes raw power consumption readings `P(t)` in **kW** and cooling temperature readings `T(t)` in **°C**, and passes them through seven computational modules to arrive at data-driven engineering decisions.

> **Explicit Note on Data:** The data in this project is **synthetically generated using a Python script** (`data/generate_data.py`) rather than measured from a physical server, which is one of the permitted data sources in the project brief. The cooling scenario parameters (`T0`, `T_amb`, `k`, `T_safe`) are **assumptions** defined in `monitoring/config.py`. All results below correspond strictly to this dataset and these assumptions.

## 1. Project Overview

- **Problem:** Raw telemetry readings contain sensor noise, missing values, and measurement errors, while operational decisions (Should we trust a reading? What is the total energy consumed? When does the system cool down below the safe threshold?) require numerical values backed by accuracy estimates.
- **Engineering Objective:** Transform raw data into actionable information and final decisions, explicitly reporting error bounds and method limitations for every result.
- **Role of Numerical Methods:** Quantifying error, estimating missing values, extracting global trends, finding threshold-crossing timestamps, estimating rates of change and accumulated energy, and simulating thermal cooling.

## 2. Project Features (The Seven Modules)

| # | Module | File | Functions | Role |
|---|--------|------|-----------|------|
| 1 | Error Report | `monitoring/error_analysis.py` | `report_error` | Computes Absolute / Relative / Percentage error and evaluates acceptance against tolerance |
| 2 | Linear Interpolation | `monitoring/interpolation.py` | `interpolate` | Estimates missing values  (interpolation), distinguishes them from extrapolation, and rejects duplicate `x` values |
| 3 | Least Squares | `monitoring/least_squares.py` | `line_fit` | Fits the trend line `P = a + b t` along with residuals and SSE |
| 4 | Root Finding | `monitoring/root_finding.py` | `bisection`, `newton` | Finds the timestamp when `T(t) = T_safe`, and rejects brackets without a sign change |
| 5 | Finite Differences | `monitoring/finite_differences.py` | `forward_diff`, `backward_diff`, `central_diff`, `second_central_diff` | Estimates rates of change and rejects `h <= 0` |
| 6 | Numerical Integration | `monitoring/integration.py` | `trapz`, `simpson` | Integrates accumulated energy in kWh and rejects odd subinterval counts in Simpson's rule |
| 7 | ODE Solvers | `monitoring/ode_solvers.py` | `euler_solve`, `rk4_solve` | Simulates thermal cooling at `h = 0.5` and `h = 0.1` |

All numerical algorithms are implemented from scratch. NumPy is used strictly for vectorized array operations and least-squares computation; neither `scipy.integrate` nor `odeint` is used.

## 3. Project Structure

```text
csc4104/
├── main.py                    # Runs all modules, prints results, and saves results/results.json
├── generate_plots.py          # Generates the four figures (PNG + PDF, 300 DPI) inside plots/
├── requirements.txt
├── README.md
├── data/
│   ├── generate_data.py       # Generates the dataset (fixed seed)
│   ├── server_data.csv        # Primary dataset: time_h, power_kW, temp_C (contains a missing cell)
│   └── ground_truth.csv       # Noise-free baseline values for comparison and verification only
├── monitoring/
│   ├── config.py              # Constants and scenario assumptions
│   ├── scenario.py            # Cooling ODE model, exact analytical solution, and data-generating power model
│   ├── data_io.py             # Data loading, validation, and gap-filling logic
│   ├── error_analysis.py  interpolation.py  least_squares.py  root_finding.py
│   ├── finite_differences.py  integration.py  ode_solvers.py
│   └── analysis.py            # Aggregates outputs across all modules (used by main and generate_plots)
├── tests/
│   ├── test_modules.py        # Unit tests (normal, boundary, and invalid edge cases)
│   └── test_pipeline.py       # Integration tests and end-to-end main execution tests
├── plots/                     # Generated visual figures
└── results/results.json       # Numerical outputs referenced in the report and presentation
```

## 4. How to Run

```bash
pip install -r requirements.txt
python main.py             # runs all modules and saves results/results.json
python generate_plots.py   # generates the figures inside plots/
pytest tests/              # runs the unit and integration tests
```
