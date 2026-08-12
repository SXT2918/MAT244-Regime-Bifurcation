"""
The regime-switching volatility model and its numerical solvers.

Model (in log-volatility deviation x):

    dx/dt = kappa * ( s(t) + beta * x - x^3 ),      sigma(t) = sigma_bar * exp(x(t))

  * x       : standardized log-volatility deviation from the calm baseline
  * kappa   : adjustment speed (1/trading days)
  * beta>0  : bistability strength
  * s(t)    : market stress (the bifurcation parameter); constant for the
              theoretical analysis, data-driven for validation:
              s(t) = a * D(t) - b,  D(t) = rolling drawdown of the index

Key theory (verified symbolically with SymPy):
  * equilibria solve s = x^3 - beta x
  * folds (saddle-node points) at x_c = +/- sqrt(beta/3),
    s = -/+ s* with  s* = 2 (beta/3)^(3/2)
  * three equilibria iff |s| < s*   (cubic discriminant 4 beta^3 - 27 s^2 > 0)
  * gradient system: dx/dt = -kappa V'(x), V(x) = x^4/4 - beta x^2/2 - s x
  * eigenvalue at an equilibrium x*: lambda = kappa (beta - 3 x*^2)
"""

import numpy as np
from scipy.integrate import solve_ivp


# ----------------------------------------------------------------------
# model right-hand side and theory helpers
# ----------------------------------------------------------------------

def rhs(x, s, beta):
    """f(x; s, beta) = s + beta*x - x^3  (kappa factored out)."""
    return s + beta * x - x ** 3


def sstar(beta):
    """Fold location: bistable iff |s| < s*."""
    return 2.0 * (beta / 3.0) ** 1.5


def equilibria(s, beta):
    """Real equilibria of s + beta x - x^3 = 0, sorted ascending."""
    r = np.roots([-1.0, 0.0, beta, s])
    real = np.sort(r[np.abs(r.imag) < 1e-9].real)
    return real


def stability(xeq, beta, kappa=1.0):
    """Eigenvalue lambda = kappa (beta - 3 x*^2); negative => stable."""
    return kappa * (beta - 3.0 * xeq ** 2)


def potential(x, s, beta):
    """V(x) = x^4/4 - beta x^2/2 - s x, so that dx/dt = -kappa V'(x)."""
    return x ** 4 / 4.0 - beta * x ** 2 / 2.0 - s * x


# ----------------------------------------------------------------------
# solvers
# ----------------------------------------------------------------------

def euler_path(x0, t, s_of_t, kappa, beta):
    """Forward Euler on the (possibly non-autonomous) model.

    t : increasing array of times (trading days); s_of_t : array aligned with t.
    """
    x = np.empty_like(t, dtype=float)
    x[0] = x0
    for k in range(len(t) - 1):
        h = t[k + 1] - t[k]
        x[k + 1] = x[k] + h * kappa * rhs(x[k], s_of_t[k], beta)
    return x


def rk45_path(x0, t, s_of_t, kappa, beta, rtol=1e-8, atol=1e-10):
    """SciPy solve_ivp (RK45, adaptive Dormand-Prince) evaluated at times t.

    s(t) is interpolated linearly between the sampled stress values.
    """
    def s_interp(tt):
        return np.interp(tt, t, s_of_t)

    sol = solve_ivp(lambda tt, xx: kappa * rhs(xx, s_interp(tt), beta),
                    (t[0], t[-1]), [x0], t_eval=t, method="RK45",
                    rtol=rtol, atol=atol, max_step=5.0)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y[0]


def sigma_from_x(x, sigma_bar):
    return sigma_bar * np.exp(x)


if __name__ == "__main__":
    # sanity: beta=1 fold at s*=0.3849; equilibria and stability at s=0.3
    b = 1.0
    print("s* =", sstar(b))
    for s in (0.0, 0.3, 0.5):
        eq = equilibria(s, b)
        print(f"s={s}: equilibria {np.round(eq, 4)}, lambda {np.round(stability(eq, b), 4)}")

    # convergence test: constant s, compare Euler at several step sizes vs RK45
    T, s0, kappa, x0 = 60.0, 0.2, 0.25, -0.9
    t_ref = np.linspace(0.0, T, 6001)
    ref = rk45_path(x0, t_ref, np.full_like(t_ref, s0), kappa, b, rtol=1e-11, atol=1e-13)
    print("\nEuler global error at T=60 (vs high-accuracy RK45):")
    for h in (5.0, 1.0, 0.5, 0.1, 0.01):
        n = int(T / h) + 1
        t = np.linspace(0.0, T, n)
        xe = euler_path(x0, t, np.full(n, s0), kappa, b)
        err = abs(xe[-1] - ref[-1])
        print(f"  h={h:5.2f}: |error| = {err:.3e}")
    t = np.linspace(0.0, T, 61)
    xr = rk45_path(x0, t, np.full(61, s0), kappa, b)
    print(f"  RK45 (default tol) error: {abs(xr[-1]-ref[-1]):.3e}")
