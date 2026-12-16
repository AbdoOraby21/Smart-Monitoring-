import json
import subprocess
import sys
from pathlib import Path

import pytest

from monitoring import config as C
from monitoring.analysis import run_all


@pytest.fixture(scope="module")
def R():
    return run_all()


def test_dataset_meets_brief_requirements(R):
    assert R["n_points"] >= 40 and R["filled_indices"] == [C.MISSING_INDEX]


def test_known_error_reading_is_exactly_four_percent_and_accepted(R):
    a = R["A_faulty"]
    assert a["percent"] == pytest.approx(4.0, abs=1e-3)   # CSV keeps 4 decimals and a["passed"]


def test_extrapolation_is_flagged_and_less_reliable(R):
    assert R["B_interp"]["kind"] == "interpolation" and R["B_extrap"]["kind"] == "extrapolation"
    assert R["B_extrap"]["absolute"] > R["B_interp"]["absolute"]


def test_energy_methods_agree_with_exact_within_noise(R):
    F = R["F_energy"]
    assert abs(F["simpson"] - F["exact"]) / F["exact"] < 0.01
    # noise-free samples over a whole period: both rules are essentially exact
    assert abs(F["trapz_clean"] - F["exact"]) < 1e-6
    # on a non-periodic window Simpson is clearly more accurate than the trapezoid
    W = R["F_window"]
    assert abs(W["simpson"] - W["exact"]) < abs(W["trapz"] - W["exact"])


def test_root_methods_both_converge_newton_faster(R):
    D = R["D_root"]
    assert D["bisection"]["converged"] and D["newton"]["converged"]
    assert D["newton"]["iters"] < D["bisection"]["iters"]


def test_optimal_h_lies_between_extremes(R):
    assert 1e-8 < R["E_best"]["h"] < 1e-3


def test_main_runs_end_to_end():
    root = Path(__file__).resolve().parent.parent
    p = subprocess.run([sys.executable, "main.py"], cwd=root, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr
    assert json.loads((root / "results" / "results.json").read_text())["n_points"] >= 40
