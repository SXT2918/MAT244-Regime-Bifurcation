"""
Parameter estimation: fit the volatility ODE to observed realized volatility.

Loss (as in the proposal):   L(theta) = mean_t [ sigma_model(t) - sigma_obs(t) ]^2

theta = (kappa, beta, a, b, sigma_bar, x0), with data-driven stress
s(t) = a * D(t) - b  where D(t) is the 125-day rolling drawdown.

Training window 1990-2019, held-out test window 2020-2024 (includes the
COVID crash).  Inside the optimization loop we integrate with forward
Euler using 2 substeps per trading day (fast, error ~1e-3); the final
fitted trajectory is recomputed with RK45 to confirm the integrator
choice does not affect the result.
"""

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize

from model import rhs, sstar, rk45_path

# Euler substeps per trading day inside the fitting loop.  The step must
# respect Euler's linear stability constraint h < 2/|lambda|; with
# kappa <= 1/day and |beta - 3x^2| up to ~7 on the turbulent branch this
# requires h < ~0.3 day, so we use h = 1/6 day for a comfortable margin.
SUBSTEPS = 6

try:
    from numba import njit
except ImportError:  # numba is an optional speed-up only
    def njit(f=None, **kw):
        return f if f is not None else (lambda g: g)


@njit(cache=True)
def _euler_core(x0, stress, kappa, beta, substeps):
    h = 1.0 / substeps
    x = np.empty(len(stress))
    xk = x0
    for k in range(len(stress)):
        sk = stress[k]                      # stress held constant within a day
        for _ in range(substeps):
            xk = xk + h * kappa * (sk + beta * xk - xk ** 3)
        x[k] = xk
    return x


def euler_daily(x0, stress, kappa, beta, substeps=SUBSTEPS):
    """Euler integration on the daily grid with fixed substeps (h = 1/substeps)."""
    return _euler_core(float(x0), np.ascontiguousarray(stress, dtype=np.float64),
                       float(kappa), float(beta), int(substeps))


def model_sigma(theta, stress):
    kappa, beta, a, b, sigma_bar, x0 = theta
    s = a * stress - b
    x = euler_daily(x0, s, kappa, beta)
    return sigma_bar * np.exp(x)


def loss(theta, stress, rv):
    sig = model_sigma(theta, stress)
    if not np.all(np.isfinite(sig)):
        return 1e6
    return float(np.mean((sig - rv) ** 2))


BOUNDS = [
    (0.005, 1.5),   # kappa   (1/day)
    (0.05, 4.0),    # beta
    (0.5, 60.0),    # a       (stress per unit drawdown)
    (0.0, 4.0),     # b       (baseline calm pull)
    (0.03, 0.40),   # sigma_bar
    (-2.0, 2.0),    # x0
]


def fit(train, seed=0, maxiter=200):
    stress = train["stress"].to_numpy()
    rv = train["rv"].to_numpy()
    result = differential_evolution(
        loss, BOUNDS, args=(stress, rv), seed=seed, maxiter=maxiter,
        popsize=20, tol=1e-8, polish=True, updating="deferred", workers=-1,
    )
    # local polish (L-BFGS-B) from the DE optimum
    pol = minimize(loss, result.x, args=(stress, rv), method="L-BFGS-B",
                   bounds=BOUNDS)
    theta = pol.x if pol.fun <= result.fun else result.x
    return theta, min(pol.fun, result.fun)


def report(theta, data, split="2020-01-01"):
    kappa, beta, a, b, sigma_bar, x0 = theta
    train, test = data.loc[:split], data.loc[split:]
    sig_all = model_sigma(theta, data["stress"].to_numpy())
    sig = pd.Series(sig_all, index=data.index)
    rmse_tr = np.sqrt(np.mean((sig.loc[:split] - train["rv"]) ** 2))
    rmse_te = np.sqrt(np.mean((sig.loc[split:] - test["rv"]) ** 2))
    ss = sstar(beta)
    out = {
        "kappa": kappa, "beta": beta, "a": a, "b": b,
        "sigma_bar": sigma_bar, "x0": x0,
        "sstar": ss,
        "timescale_days": 1.0 / kappa,
        "D_up": (b + ss) / a,     # drawdown where calm state disappears
        "D_down": (b - ss) / a,   # drawdown below which turbulent state disappears
        "rmse_train": rmse_tr, "rmse_test": rmse_te,
    }
    return out, sig


if __name__ == "__main__":
    data = pd.read_csv("data/dataset.csv", index_col=0, parse_dates=True)
    train = data.loc[:"2019-12-31"]
    print(f"train: {train.index.min().date()} -> {train.index.max().date()}  ({len(train)} obs)")

    best = None
    for seed in (0, 1, 2):
        theta, f = fit(train, seed=seed)
        print(f"seed {seed}: loss={f:.6e}  theta={np.round(theta, 4)}")
        if best is None or f < best[1]:
            best = (theta, f)

    theta, f = best
    out, sig = report(theta, data)
    for k, v in out.items():
        print(f"  {k:15s} = {v:.4f}")

    np.save("data/theta.npy", theta)
    sig.to_frame("sigma_model").to_csv("data/sigma_model.csv")

    # integrator check: RK45 vs Euler on the fitted parameters (train window)
    kappa, beta, a, b, sigma_bar, x0 = theta
    st = train["stress"].to_numpy()
    t = np.arange(len(st), dtype=float)
    x_rk = rk45_path(x0, t, a * st - b, kappa, beta)
    sig_rk = sigma_bar * np.exp(x_rk)
    sig_eu = model_sigma(theta, st)
    print(f"\nmax |RK45 - Euler(h=1/{SUBSTEPS})| in sigma units: "
          f"{np.max(np.abs(sig_rk - sig_eu)):.2e}")
