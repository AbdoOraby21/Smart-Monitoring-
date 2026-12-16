"""Cooling scenario (Newton's law of cooling) with its exact solution.

dT/dt = -k (T - T_amb),  T(0) = T0  ->  T(t) = T_amb + (T0 - T_amb) exp(-k t)
All parameters are ASSUMPTIONS defined in config.py.
"""
import math
from . import config as C


def cooling_rhs(t, T):
    return -C.K_PER_H * (T - C.T_AMB_C)


def cooling_exact(t):
    return C.T_AMB_C + (C.T0_C - C.T_AMB_C) * math.exp(-C.K_PER_H * t)


def cooling_exact_derivative(t):
    return -C.K_PER_H * (C.T0_C - C.T_AMB_C) * math.exp(-C.K_PER_H * t)


def cooling_exact_second_derivative(t):
    return C.K_PER_H ** 2 * (C.T0_C - C.T_AMB_C) * math.exp(-C.K_PER_H * t)


def safe_crossing_time_exact():
    """t* where T(t*) = T_SAFE (closed form, used only as a reference)."""
    return math.log((C.T0_C - C.T_AMB_C) / (C.T_SAFE_C - C.T_AMB_C)) / C.K_PER_H


def power_true(t):
    """Noise-free power model used to generate the synthetic data [kW]."""
    return C.P_BASE + C.P_SLOPE * t + C.P_AMP * math.sin(2 * math.pi * t / C.P_PERIOD)


def power_true_derivative(t):
    return C.P_SLOPE + C.P_AMP * 2 * math.pi / C.P_PERIOD * math.cos(2 * math.pi * t / C.P_PERIOD)


def energy_true(t_end):
    """Exact integral of power_true over [0, t_end] [kWh]."""
    w = 2 * math.pi / C.P_PERIOD
    return (C.P_BASE * t_end + C.P_SLOPE * t_end ** 2 / 2
            + C.P_AMP * (1 - math.cos(w * t_end)) / w)
