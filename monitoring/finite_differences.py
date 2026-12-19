"""Member E( Abdallah Hussien ) - Finite differences (Lecture 6)."""


def _check_h(h):
    if h <= 0:
        raise ValueError("h must be positive")


def forward_diff(f, x, h):
    _check_h(h)
    return (f(x + h) - f(x)) / h


def backward_diff(f, x, h):
    _check_h(h)
    return (f(x) - f(x - h)) / h


def central_diff(f, x, h):
    _check_h(h)
    return (f(x + h) - f(x - h)) / (2 * h)


def second_central_diff(f, x, h):
    _check_h(h)
    return (f(x + h) - 2 * f(x) + f(x - h)) / (h * h)
