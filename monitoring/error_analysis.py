"""Member A - Error analysis (Lecture 1)."""
import math


def report_error(exact, approximate, tolerance):
    """Absolute / relative / percentage error and an acceptance flag.

    tolerance is an ABSOLUTE tolerance in the same unit as the quantity.
    Relative and percentage error are None when exact == 0.
    """
    for name, v in (("exact", exact), ("approximate", approximate), ("tolerance", tolerance)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f"{name} must be a finite number, got {v!r}")
    if tolerance < 0:
        raise ValueError("tolerance must be non-negative")
    absolute = abs(exact - approximate)
    if exact == 0:
        relative = percent = None
    else:
        relative = absolute / abs(exact)
        percent = 100.0 * relative
    return {"absolute": absolute, "relative": relative, "percent": percent,
            "passed": absolute <= tolerance}
