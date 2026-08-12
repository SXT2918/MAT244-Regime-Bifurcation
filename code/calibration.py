"""
Two-stage ("anchored") calibration — the specification used in the report.

Plain least squares over all six parameters does not identify the regime
structure: very different parameter configurations (smooth tracking of
s(t); rapid basin flickering with a tiny bistable band) reach similar MSE.
Instead of asking the optimizer to discover the regime structure, we anchor
the structural parameters to directly observable features of the data and
reserve least squares for the one genuinely dynamical parameter.

Stage 1 (anchoring, no optimizer):
  * label empirical regimes with a two-threshold (hysteresis) rule:
      turbulent when rv >= RV_HI, calm when rv <= RV_LO,
      keep the previous label in between (avoids flicker);
  * sigma_bar = geometric mean of the calm and turbulent median vols,
    beta from the branch separation:  at s = 0 the stable branches sit at
    x = +/- sqrt(beta), so   sqrt(beta) = ln(sigma_turb / sigma_calm) / 2;
  * (a, b) from the empirical switch thresholds: D_up = median drawdown at
    calm->turbulent flips, D_down = median drawdown at turbulent->calm
    flips; requiring the folds to occur exactly there gives
        a * D_up   - b = +s*,      a * D_down - b = -s*
    =>  a = 2 s* / (D_up - D_down),   b = a * D_down + s*.

Stage 2 (least squares, 1 parameter):
  * fit the adjustment speed kappa by minimizing the proposal's loss
    mean[(sigma_model - rv)^2] on the training window (1990-2019).
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from model import sstar, equilibria
from fitting import euler_daily

RV_HI = 0.25   # annualized vol above this => turbulent
RV_LO = 0.18   # annualized vol below this => calm


def label_regimes(rv, hi=RV_HI, lo=RV_LO):
    """Two-threshold hysteresis labeling: -1 calm, +1 turbulent."""
    lab = np.zeros(len(rv), dtype=int)
    cur = -1
    v = rv.to_numpy()
    for k in range(len(v)):
        if v[k] >= hi:
            cur = 1
        elif v[k] <= lo:
            cur = -1
        lab[k] = cur
    return pd.Series(lab, index=rv.index, name="regime")


def anchor(train):
    """Stage 1: structural parameters from data features."""
    lab = label_regimes(train["rv"])
    sig_calm = train["rv"][lab == -1].median()
    sig_turb = train["rv"][lab == 1].median()

    sigma_bar = float(np.sqrt(sig_calm * sig_turb))
    beta = float((np.log(sig_turb / sig_calm) / 2.0) ** 2)
    ss = sstar(beta)

    flips = lab.diff()
    up_dates = lab.index[flips == 2]      # calm -> turbulent
    down_dates = lab.index[flips == -2]   # turbulent -> calm
    D_up = float(train["stress"].loc[up_dates].median())
    D_down = float(train["stress"].loc[down_dates].median())

    a = 2.0 * ss / (D_up - D_down)
    b = a * D_down + ss

    info = dict(sig_calm=sig_calm, sig_turb=sig_turb,
                n_up=len(up_dates), n_down=len(down_dates),
                D_up=D_up, D_down=D_down)
    return dict(beta=beta, sigma_bar=sigma_bar, a=a, b=b, sstar=ss), info, lab


def fit_kappa(train, anc, x0=None):
    """Stage 2: 1-D least squares over kappa."""
    stress = train["stress"].to_numpy()
    rv = train["rv"].to_numpy()
    s = anc["a"] * stress - anc["b"]
    if x0 is None:  # start on the calm branch at the initial stress
        x0 = float(equilibria(s[0], anc["beta"])[0])

    def loss_k(kappa):
        x = euler_daily(x0, s, kappa, anc["beta"])
        sig = anc["sigma_bar"] * np.exp(x)
        return float(np.mean((sig - rv) ** 2))

    res = minimize_scalar(loss_k, bounds=(0.02, 1.0), method="bounded",
                          options={"xatol": 1e-5})
    return float(res.x), float(res.fun), x0


def simulate(theta, data):
    kappa, beta, a, b, sigma_bar, x0 = theta
    s = a * data["stress"].to_numpy() - b
    x = euler_daily(x0, s, kappa, beta)
    sig = pd.Series(sigma_bar * np.exp(x), index=data.index, name="sigma_model")

    basin = np.zeros(len(s), dtype=int)
    for k in range(len(s)):
        eq = equilibria(s[k], beta)
        basin[k] = (-1 if x[k] < eq[1] else 1) if len(eq) == 3 else (-1 if eq[0] < 0 else 1)
    return sig, pd.Series(basin, index=data.index, name="basin")


def episodes(basin):
    """Contiguous turbulent episodes (start, end)."""
    out, start = [], None
    b = basin.to_numpy()
    for k in range(len(b)):
        if b[k] == 1 and start is None:
            start = basin.index[k]
        elif b[k] == -1 and start is not None:
            out.append((start, basin.index[k - 1]))
            start = None
    if start is not None:
        out.append((start, basin.index[-1]))
    return out


if __name__ == "__main__":
    data = pd.read_csv("data/dataset.csv", index_col=0, parse_dates=True)
    train, split = data.loc[:"2019-12-31"], "2020-01-01"

    anc, info, lab = anchor(train)
    print("Stage 1 anchors:")
    for k, v in {**info, **anc}.items():
        print(f"  {k:10s} = {v:.4f}" if isinstance(v, float) else f"  {k:10s} = {v}")

    kappa, f, x0 = fit_kappa(train, anc)
    print(f"\nStage 2: kappa = {kappa:.4f}  (timescale {1/kappa:.1f} days), train MSE {f:.5e}, x0 = {x0:.4f}")

    theta = (kappa, anc["beta"], anc["a"], anc["b"], anc["sigma_bar"], x0)
    np.save("data/theta_anchored.npy", np.array(theta))

    sig, basin = simulate(theta, data)
    sig.to_frame().assign(basin=basin).to_csv("data/sigma_model_anchored.csv")

    rmse_tr = float(np.sqrt(np.mean((sig.loc[:split] - data.rv.loc[:split]) ** 2)))
    rmse_te = float(np.sqrt(np.mean((sig.loc[split:] - data.rv.loc[split:]) ** 2)))
    print(f"RMSE train {rmse_tr:.4f}, test {rmse_te:.4f}, corr {np.corrcoef(sig, data.rv)[0,1]:.3f}")
    print(f"drawdown thresholds: D_up {(anc['b']+anc['sstar'])/anc['a']*100:.1f}%, "
          f"D_down {(anc['b']-anc['sstar'])/anc['a']*100:.1f}%")

    eps = episodes(basin)
    print(f"\nturbulent episodes ({len(eps)}):")
    for s0, e0 in eps:
        print(f"  {s0.date()} -> {e0.date()}  ({(e0-s0).days} days)")
