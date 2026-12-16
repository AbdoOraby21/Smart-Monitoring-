import math
import numpy as np
import pytest

from monitoring import config as C
from monitoring import scenario as S
from monitoring.error_analysis import report_error
from monitoring.interpolation import interpolate
from monitoring.least_squares import line_fit
from monitoring.root_finding import bisection, newton
from monitoring.finite_differences import (forward_diff, backward_diff, central_diff,
                                           second_central_diff)
from monitoring.integration import trapz, simpson
from monitoring.ode_solvers import euler_solve, rk4_solve
from monitoring.data_io import fill_missing


# ---------------- A: error report (valid, edge, invalid, hand check) ----------
def test_error_hand_calculation_pi():
    r = report_error(math.pi, 3.14, 0.001)
    assert r["absolute"] == pytest.approx(0.00159265, abs=1e-8)   # Lecture 1, Example 1
    assert r["passed"] is False


def test_error_percent_4_with_5_percent_tolerance_is_accepted():   # group case 1
    r = report_error(100.0, 104.0, 5.0)
    assert r["percent"] == pytest.approx(4.0) and r["passed"] is True


def test_error_zero_reference_edge_case():
    r = report_error(0.0, 0.5, 1.0)
    assert r["relative"] is None and r["percent"] is None and r["passed"] is True


def test_error_rejects_invalid_input():
    with pytest.raises(ValueError):
        report_error(1.0, float("nan"), 0.1)
    with pytest.raises(ValueError):
        report_error(1.0, 1.1, -0.1)


# ---------------- B: interpolation -------------------------------------------
def test_interpolation_lecture_example():
    v, kind = interpolate([0, 10], [20, 24], 6)
    assert v == pytest.approx(22.4) and kind == "interpolation"


def test_extrapolation_is_flagged():                                # group case 2
    v, kind = interpolate([0, 10], [20, 24], 15)
    assert kind == "extrapolation" and v == pytest.approx(26.0)


def test_interpolation_rejects_repeated_x():
    with pytest.raises(ValueError):
        interpolate([0, 0, 10], [1, 2, 3], 5)


def test_fill_missing_rejects_boundary_gap():
    with pytest.raises(ValueError):
        fill_missing(np.arange(4.0), [np.nan, 1, 2, 3])


# ---------------- C: least squares -------------------------------------------
def test_line_fit_lecture_example():
    a, b, pred, res, sse = line_fit([1, 2, 3], [2, 3, 5])
    assert a == pytest.approx(1 / 3) and b == pytest.approx(1.5)
    assert sse == pytest.approx(1 / 6) and abs(res.sum()) < 1e-12


def test_line_fit_rejects_constant_x_and_nan():
    with pytest.raises(ValueError):
        line_fit([1, 1, 1], [1, 2, 3])
    with pytest.raises(ValueError):
        line_fit([1, 2, 3], [1, np.nan, 3])


# ---------------- D: roots -----------------------------------------------------
def test_bisection_and_newton_sqrt2():
    f = lambda x: x * x - 2
    rb, hb, okb = bisection(f, 1, 2, tol=1e-10)
    rn, hn, okn = newton(f, lambda x: 2 * x, 1.5, tol=1e-10)
    assert okb and okn
    assert rb == pytest.approx(math.sqrt(2), abs=1e-9) and rn == pytest.approx(math.sqrt(2), abs=1e-12)
    assert len(hn) - 1 < len(hb)                                    # Newton needs fewer iterations


def test_invalid_bracket_rejected_and_valid_solved_two_ways():     # group case 3
    f = lambda x: x * x - 2
    with pytest.raises(ValueError):
        bisection(f, 2, 3)
    assert bisection(f, 1, 2)[2] and newton(f, lambda x: 2 * x, 1.0)[2]


def test_newton_zero_derivative():
    with pytest.raises(ZeroDivisionError):
        newton(lambda x: x * x + 1, lambda x: 2 * x, 0.0)


# ---------------- E: finite differences ------------------------------------------
def test_differences_on_quadratic():
    f = lambda x: x * x
    assert forward_diff(f, 2, 0.1) == pytest.approx(4.1)
    assert backward_diff(f, 2, 0.1) == pytest.approx(3.9)
    assert central_diff(f, 2, 0.1) == pytest.approx(4.0)
    assert second_central_diff(f, 2, 0.1) == pytest.approx(2.0)


@pytest.mark.parametrize("h", [0, -0.1])
def test_nonpositive_h_rejected(h):
    with pytest.raises(ValueError):
        central_diff(math.sin, 1.0, h)


def test_tiny_h_is_worse_than_moderate_h():                        # rounding vs truncation
    exact = S.cooling_exact_derivative(1.0)
    e_mid = abs(central_diff(S.cooling_exact, 1.0, 1e-5) - exact)
    e_tiny = abs(central_diff(S.cooling_exact, 1.0, 1e-12) - exact)
    assert e_tiny > 100 * e_mid


# ---------------- F: integration -------------------------------------------------
def test_integration_lecture_examples():
    x, y = [0, 1, 2], [0, 1, 4]
    assert trapz(x, y) == pytest.approx(3.0)
    assert simpson(x, y) == pytest.approx(8 / 3)
    assert trapz([0, 1, 2, 3], [2, 3, 4, 3]) == pytest.approx(9.5)   # 9.5 kWh example


def test_simpson_rejects_odd_number_of_intervals():                # group case 4
    with pytest.raises(ValueError):
        simpson([0, 1, 2, 3], [0, 1, 4, 9])


def test_simpson_rejects_uneven_spacing():
    with pytest.raises(ValueError):
        simpson([0, 1, 3], [0, 1, 9])


# ---------------- G/H: ODE ---------------------------------------------------------
def test_lecture_one_step_values():
    f = lambda t, y: y
    assert euler_solve(f, 0, 1, 0.1, 0.1)[1][-1] == pytest.approx(1.1)
    assert rk4_solve(f, 0, 1, 0.1, 0.1)[1][-1] == pytest.approx(1.105170833, abs=1e-9)


def test_euler_vs_rk4_on_cooling():                                # group case 5
    errs = {}
    for name, solver in (("E", euler_solve), ("R", rk4_solve)):
        for h in (0.5, 0.1):
            t, y = solver(S.cooling_rhs, 0, C.T0_C, h, C.T_END_H)
            errs[(name, h)] = abs(y[-1] - S.cooling_exact(t[-1]))
    assert errs[("E", 0.1)] < errs[("E", 0.5)]
    assert errs[("R", 0.1)] < errs[("R", 0.5)]
    assert errs[("R", 0.5)] < errs[("E", 0.1)]                    # RK4 at h=0.5 beats Euler at h=0.1


def test_euler_unstable_for_large_step():
    _, y = euler_solve(S.cooling_rhs, 0, C.T0_C, 2.5, 5.0)         # k*h = 2.25 > 2
    assert abs(y[-1] - C.T_AMB_C) > abs(y[0] - C.T_AMB_C)


def test_ode_rejects_bad_step():
    with pytest.raises(ValueError):
        euler_solve(S.cooling_rhs, 0, 1, 0, 1)
    with pytest.raises(ValueError):
        rk4_solve(S.cooling_rhs, 0, 1, 0.3, 1.0)                   # 1.0 not a multiple of 0.3
