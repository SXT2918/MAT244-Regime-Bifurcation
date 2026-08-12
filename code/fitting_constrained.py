"""
Structurally-identified ("regime-anchored") fit.

The unconstrained least-squares fit (fitting.py) converges to a solution in
which the state never leaves the upper basin: the cubic's lower branch is
economically meaningless (sigma ~ 0.4%) and regime changes are represented
by smooth tracking of s(t) rather than by bifurcation events.  This is an
identifiability failure of the plain MSE loss, not of the model: the loss
cannot distinguish "two branches carry the two regimes" from "one branch
does all the work".

We therefore impose the modeling assumptions as constraints:

  (i)   calm regime = lower stable branch, turbulent = upper stable branch,
        so beta is bounded so that the branch ratio e^{2 sqrt(beta)} is a
        realistic calm-to-turbulent volatility ratio (~3x-20x);
  (ii)  at zero drawdown (market at its recent peak) only the calm state
        exists:  s(0) = -b <= -s*, enforced by  b = s*(beta) + delta, delta>0;
  (iii) the state starts in the calm basin (x0 < 0).

Parameters theta = (kappa, beta, a, delta, sigma_bar, x0).
"""

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize

from model import sstar, equilibria
from fitting import euler_daily, SUBSTEPS


def unpack(theta):
    kappa, beta, a, delta, sigma_bar, x0 = theta
    b = sstar(beta) + delta
    return kappa, beta, a, b, sigma_bar, x0


def model_sigma(theta, stress):
    kappa, beta, a, b, sigma_bar, x0 = unpack(theta)
    s = a * stress - b
    x = euler_daily(x0, s, kappa, beta)
    return sigma_bar * np.exp(x)


def loss(theta, stress, rv):
    sig = model_sigma(theta, stress)
    if not np.all(np.isfinite(sig)):
        return 1e6
    return float(np.mean((sig - rv) ** 2))


BOUNDS = [
    (0.02, 1.0),    # kappa: allow fast enough adjustment for crash dynamics
    (0.30, 1.60),   # beta: branch ratio e^{2 sqrt(beta)} in ~[3, 12.5]
    (1.0, 80.0),    # a
    (0.01, 1.50),   # delta = b - s*  (>0: calm-only at zero drawdown)
    (0.10, 0.40),   # sigma_bar
    (-1.5, 0.0),    # x0 in the calm basin
]


def fit(train, seed=0, maxiter=250):
    stress = train["stress"].to_numpy()
    rv = train["rv"].to_numpy()
    result = differential_evolution(
        loss, BOUNDS, args=(stress, rv), seed=seed, maxiter=maxiter,
        popsize=25, tol=1e-9, polish=True, updating="deferred", workers=-1,
    )
    pol = minimize(loss, result.x, args=(stress, rv), method="L-BFGS-B",
                   bounds=BOUNDS)
    if pol.fun <= result.fun:
        return pol.x, pol.fun
    return result.x, result.fun


def diagnostics(theta, data, split="2020-01-01"):
    kappa, beta, a, b, sigma_bar, x0 = unpack(theta)
    ss = sstar(beta)
    stress = data["stress"].to_numpy()
    s = a * stress - b
    sig = model_sigma(theta, stress)
    x = np.log(sig / sigma_bar)

    # basin occupancy and fold-crossing (jump) events
    basin = np.zeros(len(s), dtype=int)  # -1 low, +1 high
    for k in range(len(s)):
        eq = equilibria(s[k], beta)
        if len(eq) == 3:
            basin[k] = -1 if x[k] < eq[1] else 1
        else:
            basin[k] = -1 if eq[0] < 0 else 1
    switches = np.where(np.diff(basin) != 0)[0]

    sigd = pd.Series(sig, index=data.index)
    rmse_tr = np.sqrt(np.mean((sigd.loc[:split] - data.rv.loc[:split]) ** 2))
    rmse_te = np.sqrt(np.mean((sigd.loc[split:] - data.rv.loc[split:]) ** 2))

    out = {
        "kappa": kappa, "beta": beta, "a": a, "b": b, "delta": b - ss,
        "sigma_bar": sigma_bar, "x0": x0, "sstar": ss,
        "timescale_days": 1 / kappa,
        "D_up_pct": 100 * (b + ss) / a, "D_down_pct": 100 * (b - ss) / a,
        "sigma_calm_s0": sigma_bar * np.exp(equilibria(-b, beta)[0]),
        "rmse_train": rmse_tr, "rmse_test": rmse_te,
        "corr": np.corrcoef(sig, data.rv)[0, 1],
        "n_switches": len(switches),
        "pct_high_basin": 100 * (basin == 1).mean(),
    }
    return out, sigd, pd.Series(basin, index=data.index)


if __name__ == "__main__":
    data = pd.read_csv("data/dataset.csv", index_col=0, parse_dates=True)
    train = data.loc[:"2019-12-31"]

    best = None
    for seed in (0, 1, 2):
        theta, f = fit(train, seed=seed)
        print(f"seed {seed}: loss={f:.6e}  theta={np.round(theta, 4)}")
        if best is None or f < best[1]:
            best = (theta, f)
    theta, f = best

    out, sigd, basin = diagnostics(theta, data)
    for k, v in out.items():
        print(f"  {k:15s} = {v:.4f}")

    np.save("data/theta_constrained.npy", theta)
    sigd.to_frame("sigma_model").assign(basin=basin).to_csv("data/sigma_model_constrained.csv")

    # dates of basin switches (for comparison with known market events)
    sw = basin[basin.diff() != 0].iloc[1:]
    print("\nbasin switch dates (first 40):")
    print(sw.head(40).to_string())
