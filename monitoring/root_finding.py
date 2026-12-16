"""Member D - Root finding (Lecture 5). Both return (root, history, converged).

history rows: (k, x_k, |f(x_k)|)
"""


def bisection(f, a, b, tol=1e-10, max_iter=100):
    fa, fb = f(a), f(b)
    if a >= b:
        raise ValueError("need a < b")
    if fa * fb > 0:
        raise ValueError("interval has no sign change: f(a)*f(b) > 0")
    history = []
    c = a
    for k in range(1, max_iter + 1):
        c = (a + b) / 2
        fc = f(c)
        history.append((k, c, abs(fc)))
        if abs(fc) < tol or (b - a) / 2 < tol:
            return c, history, True
        if fa * fc < 0:
            b, fb = c, fc
        else:
            a, fa = c, fc
    return c, history, False


def newton(f, df, x0, tol=1e-10, max_iter=50):
    x = float(x0)
    history = [(0, x, abs(f(x)))]
    for k in range(1, max_iter + 1):
        d = df(x)
        if d == 0:
            raise ZeroDivisionError("derivative is zero: Newton step undefined")
        x_new = x - f(x) / d
        history.append((k, x_new, abs(f(x_new))))
        if abs(f(x_new)) < tol and abs(x_new - x) < tol:
            return x_new, history, True
        x = x_new
    return x, history, False
