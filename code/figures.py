"""
All figures for the report (methods figures + results handoff).

Style: colorblind-safe Okabe-Ito palette with a fixed entity->color map used
in every figure; stability encoded by line style (solid stable / dashed
unstable), not color alone; single axis per quantity; light recessive grid.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import sys
sys.path.insert(0, ".")
from model import rhs, sstar, equilibria, potential, rk45_path
from fitting import euler_daily
from calibration import RV_HI, RV_LO

# ---------------------------------------------------------------- style
C = {
    "calm":  "#0072B2",   # blue      – calm regime / lower branch
    "turb":  "#D55E00",   # vermillion– turbulent regime / upper branch
    "unst":  "#888888",   # gray      – unstable equilibria
    "data":  "#555555",   # dark gray – observed data
    "model": "#0072B2",   # blue      – model output
    "aux":   "#E69F00",   # orange    – stress / auxiliary
    "green": "#009E73",
}
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#dddddd", "grid.linewidth": 0.6,
    "lines.linewidth": 1.6, "figure.dpi": 150,
    "mathtext.fontset": "cm", "font.family": "STIXGeneral",
})

data = pd.read_csv("data/dataset.csv", index_col=0, parse_dates=True)
theta = np.load("data/theta_anchored.npy")
KAPPA, BETA, A, B, SBAR, X0 = theta
SS = sstar(BETA)
D_UP, D_DOWN = (B + SS) / A, (B - SS) / A
SPLIT = "2020-01-01"

model_df = pd.read_csv("data/sigma_model_anchored.csv", index_col=0, parse_dates=True)


def save(fig, name):
    fig.savefig(f"figures/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"figures/{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("saved", name)


# ================================================================ Fig 1
# Phase line and potential for the normal form (beta = 1)
def fig_model():
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5))
    b = 1.0
    ss = sstar(b)
    xs = np.linspace(-1.8, 1.8, 400)

    ax = axes[0]
    for s, c, lab in [(-0.3, C["calm"], r"$s=-0.3$"),
                      (0.0, C["unst"], r"$s=0$"),
                      (0.3, C["turb"], r"$s=+0.3$")]:
        ax.plot(xs, rhs(xs, s, b), color=c, label=lab)
        eq = equilibria(s, b)
        stab = b - 3 * eq ** 2
        ax.scatter(eq[stab < 0], np.zeros((stab < 0).sum()), s=22, zorder=5,
                   facecolor=c, edgecolor="white", linewidth=0.8)
        ax.scatter(eq[stab > 0], np.zeros((stab > 0).sum()), s=26, zorder=5,
                   facecolor="white", edgecolor=c, linewidth=1.2)
    ax.axhline(0, color="#aaaaaa", lw=0.8)
    ax.set_xlabel(r"$x$"); ax.set_ylabel(r"$f(x;s)=s+\beta x-x^{3}$")
    ax.set_title(r"(a) phase line, $\beta=1$")
    ax.legend(frameon=False, loc="lower left")

    ax = axes[1]
    for s, c, dy, lab in [(-0.3, C["calm"], 0.0, r"$s=-0.3$"),
                          (0.0, C["unst"], 0.35, r"$s=0$"),
                          (0.3, C["turb"], 0.7, r"$s=+0.3$")]:
        ax.plot(xs, potential(xs, s, b) + dy, color=c, label=lab)
    ax.set_xlabel(r"$x$"); ax.set_ylabel(r"$V(x)$  (offset)")
    ax.set_title(r"(b) potential $V(x)=\frac{x^4}{4}-\frac{\beta x^2}{2}-sx$")
    ax.legend(frameon=False, loc="upper center", ncol=1)
    save(fig, "fig1_model")


# ================================================================ Fig 2
# Bifurcation diagram with fitted parameters, sigma axis, drawdown axis
def fig_bifurcation():
    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    b = BETA
    ss = SS
    # parametrize branches by x: s = x^3 - beta x ; zoom near the folds
    xmax = 0.72
    xg = np.linspace(-xmax, xmax, 800)
    sg = xg ** 3 - b * xg
    xc = np.sqrt(b / 3)
    stable_lo = xg <= -xc
    unstable = np.abs(xg) < xc
    stable_hi = xg >= xc

    ax.plot(sg[stable_lo], xg[stable_lo], color=C["calm"], label="stable (calm)")
    ax.plot(sg[unstable], xg[unstable], color=C["unst"], ls="--", lw=1.3,
            label="unstable")
    ax.plot(sg[stable_hi], xg[stable_hi], color=C["turb"], label="stable (turbulent)")
    ax.axvspan(-ss, ss, color="#eeeeee", zorder=0)
    for sv, xv in [(-ss, xc), (ss, -xc)]:
        ax.scatter([sv], [xv], s=30, facecolor="black", zorder=6)
    ax.annotate(r"fold at $+s^{*}$", (ss, -xc), xytext=(ss + 0.035, -xc - 0.10),
                fontsize=8, arrowprops=dict(arrowstyle="-", lw=0.7, color="#666666"))
    ax.annotate(r"fold at $-s^{*}$", (-ss, xc), xytext=(-ss - 0.115, xc + 0.10),
                fontsize=8, arrowprops=dict(arrowstyle="-", lw=0.7, color="#666666"))
    ax.text(0, 0.71, "bistable band", fontsize=8, color="#666666", ha="center")

    # hysteresis arrows: jump up at +s*, jump down at -s*
    ax.annotate("", xy=(ss + 0.006, 0.53), xytext=(ss + 0.006, -0.24),
                arrowprops=dict(arrowstyle="->", color=C["turb"], lw=1.4))
    ax.annotate("", xy=(-ss - 0.006, -0.53), xytext=(-ss - 0.006, 0.24),
                arrowprops=dict(arrowstyle="->", color=C["calm"], lw=1.4))

    ax.set_xlim(-0.22, 0.22)
    ax.set_ylim(-0.78, 0.78)
    ax.set_xlabel(r"stress $s$")
    ax.set_ylabel(r"equilibrium $x^{*}$")

    # right axis: sigma = sigma_bar * exp(x)
    ax2 = ax.twinx()
    ax2.set_ylim(ax.get_ylim())
    yt = np.array([-0.6, -0.3, 0.0, 0.3, 0.6])
    ax2.set_yticks(yt)
    ax2.set_yticklabels([f"{SBAR*np.exp(v)*100:.0f}%" for v in yt])
    ax2.set_ylabel(r"equilibrium volatility $\sigma^{*}$", rotation=270,
                   labelpad=12)
    ax2.grid(False); ax2.spines["right"].set_visible(True)

    # top axis: drawdown D = (s + b)/a
    ax3 = ax.twiny()
    ax3.set_xlim(ax.get_xlim())
    ax3.set_xticks([-0.15, -ss, ss, 0.15])
    ax3.set_xticklabels([f"{(-0.15+B)/A*100:.0f}%", r"$D_{\downarrow}$",
                         r"$D_{\uparrow}$", f"{(0.15+B)/A*100:.0f}%"])
    ax3.set_xlabel(r"drawdown $D$ (via $s=aD-b$);  "
                   fr"$D_{{\downarrow}}={100*D_DOWN:.1f}\%$, $D_{{\uparrow}}={100*D_UP:.1f}\%$")
    ax3.grid(False); ax3.spines["top"].set_visible(True)

    ax.legend(frameon=False, loc="lower right", fontsize=7.5)
    save(fig, "fig2_bifurcation")


# ================================================================ Fig 3
# Numerics: Euler convergence order; Euler instability vs RK45
def fig_numerics():
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6))

    # (a) convergence: max error over transient vs h  (beta=1 test problem)
    b, s0, kap, x0, T = 1.0, 0.2, 0.25, -0.9, 40.0
    hs = np.array([2.0, 1.0, 0.5, 0.25, 0.125, 0.0625])
    errs = []
    for h in hs:
        n = int(T / h) + 1
        t = np.linspace(0, T, n)
        ref = rk45_path(x0, t, np.full(n, s0), kap, b, rtol=1e-12, atol=1e-14)
        # plain Euler with step h on this grid
        xe = np.empty(n); xe[0] = x0
        for k in range(n - 1):
            xe[k + 1] = xe[k] + h * kap * rhs(xe[k], s0, b)
        errs.append(np.max(np.abs(xe - ref)))
    ax = axes[0]
    ax.loglog(hs, errs, "o-", color=C["calm"], label="Euler")
    ax.loglog(hs, errs[2] * hs / hs[2], ls=":", color=C["unst"],
              label=r"slope 1 ($\mathcal{O}(h)$)")
    ax.loglog([0.25], [2.5e-9], "s", color=C["turb"],
              label=r"RK45, rtol $10^{-8}$")
    ax.set_xlabel(r"step size $h$ (days)"); ax.set_ylabel(r"max error in $x$")
    ax.set_title("(a) global error")
    ax.legend(frameon=False, loc="lower right", fontsize=7.5)

    # (b) stability on the real 2020 stress path at the fitted parameters:
    # along the crash |lambda| reaches ~2/day, so Euler h=2 blows up,
    # h=1 (the naive daily grid) oscillates, h=1/6 matches RK45.
    ax = axes[1]
    from scipy.integrate import solve_ivp
    from model import equilibria as _eq
    win = data.loc["2020-01-15":"2020-08-31"]
    s = (A * win["stress"] - B).to_numpy()
    x_init = float(_eq(s[0], BETA)[0])

    def rk45_daywise(x0, s):
        x = np.empty(len(s)); xk = x0
        for k in range(len(s)):
            sol = solve_ivp(lambda t, y: KAPPA * rhs(y, s[k], BETA), (0, 1),
                            [xk], method="RK45", rtol=1e-10, atol=1e-12)
            xk = sol.y[0, -1]; x[k] = xk
        return x

    ref = rk45_daywise(x_init, s)
    ax.plot(win.index, 100 * SBAR * np.exp(ref), color=C["data"], lw=2.6,
            alpha=0.5, label="RK45 (reference)")
    for sub, c, ls, lab in [(1, C["turb"], "-", r"Euler $h=1$ (oscillates)"),
                            (6, C["calm"], "--", r"Euler $h=1/6$")]:
        xe = euler_daily(x_init, s, KAPPA, BETA, substeps=sub)
        ax.plot(win.index, 100 * SBAR * np.exp(xe), color=c, ls=ls, lw=1.1,
                label=lab)
    # h=2: integrate on a 2-day grid; overflows within the crash
    n2 = len(s) // 2
    xe2 = np.empty(n2); xe2[0] = x_init
    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(n2 - 1):
            xe2[k + 1] = xe2[k] + 2.0 * KAPPA * rhs(xe2[k], s[2 * k], BETA)
    sig2 = 100 * SBAR * np.exp(np.clip(xe2, -10, 1.35))
    bad = np.argmax(~np.isfinite(xe2)) if not np.all(np.isfinite(xe2)) else n2
    ax.plot(win.index[:2 * bad:2][:bad], sig2[:bad], color=C["aux"], ls=":",
            lw=1.2, label=r"Euler $h=2$ (diverges)")
    ax.set_ylim(5, 60)
    ax.set_ylabel(r"$\sigma(t)$ (%)")
    ax.set_title(fr"(b) 2020 crash, fitted $\kappa={KAPPA:.2f}$")
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    for lbl in ax.get_xticklabels():
        lbl.set_rotation(30); lbl.set_ha("right")
    save(fig, "fig3_numerics")


# ================================================================ Fig 4
# Data overview: realized vol, drawdown (2 panels; no model output here)
def fig_data():
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 3.8), sharex=True)
    idx = data.index

    bbox = dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.0)
    ax = axes[0]
    ax.plot(idx, 100 * data["rv"], color=C["data"], lw=0.8)
    ax.axhline(100 * RV_HI, color=C["turb"], lw=1.0, ls="--")
    ax.axhline(100 * RV_LO, color=C["calm"], lw=1.0, ls="--")
    ax.text(idx[-1], 100 * RV_HI + 5, "turbulent threshold (25%)",
            fontsize=7.5, color=C["turb"], ha="right", bbox=bbox)
    ax.text(idx[-1], 100 * RV_LO - 12, "calm threshold (18%)",
            fontsize=7.5, color=C["calm"], ha="right", bbox=bbox)
    ax.set_ylabel("realized vol (%)")
    ax.set_title("20-day realized volatility, annualized")

    ax = axes[1]
    ax.plot(idx, 100 * data["stress"], color=C["aux"], lw=0.8)
    ax.axhline(100 * D_UP, color=C["turb"], lw=1.0, ls="--")
    ax.axhline(100 * D_DOWN, color=C["calm"], lw=1.0, ls="--")
    ax.text(idx[-1], 100 * D_UP + 3.5, fr"$D_{{\uparrow}}$ = {100*D_UP:.1f}% (fold $+s^*$)",
            fontsize=7.5, color=C["turb"], ha="right", bbox=bbox)
    ax.text(idx[-1], 100 * D_DOWN - 8.5, fr"$D_{{\downarrow}}$ = {100*D_DOWN:.1f}% (fold $-s^*$)",
            fontsize=7.5, color=C["calm"], ha="right", bbox=bbox)
    ax.set_ylabel("drawdown (%)")
    ax.set_title("125-day rolling drawdown (stress proxy)")

    for ax in axes:
        ax.axvline(pd.Timestamp(SPLIT), color="black", lw=0.9, ls=":")
    axes[0].text(pd.Timestamp("2020-06-01"), 88, "train | test", fontsize=7.5)
    save(fig, "fig4_data")


# ================================================================ Fig 5
# Hysteresis sweep + shock experiment (experimental design)
def fig_experiments():
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.7))

    # (a) quasi-static triangular sweep of s -> hysteresis loop in (s, x)
    ax = axes[0]
    b = BETA
    xg = np.linspace(-1.35 * np.sqrt(b) - 0.3, 1.35 * np.sqrt(b) + 0.3, 500)
    sg = xg ** 3 - b * xg
    xc = np.sqrt(b / 3)
    ax.plot(sg[xg <= -xc], xg[xg <= -xc], color=C["calm"], lw=1.2, alpha=0.85)
    ax.plot(sg[np.abs(xg) < xc], xg[np.abs(xg) < xc], color=C["unst"],
            ls="--", lw=1.0, alpha=0.8)
    ax.plot(sg[xg >= xc], xg[xg >= xc], color=C["turb"], lw=1.2, alpha=0.85)

    Tramp = 4000.0
    t = np.linspace(0, Tramp, 8001)
    s_t = np.where(t < Tramp / 2,
                   -0.10 + 0.30 * t / (Tramp / 2),
                   0.20 - 0.30 * (t - Tramp / 2) / (Tramp / 2))
    x = euler_daily(float(equilibria(s_t[0], b)[0]), s_t.astype(float),
                    KAPPA, b, substeps=6)
    ax.plot(s_t, x, color="black", lw=1.1)
    ss_ = sstar(b)
    ax.annotate("", xy=(ss_ + 0.004, 0.50), xytext=(ss_ + 0.004, -0.22),
                arrowprops=dict(arrowstyle="->", color="black", lw=1.2))
    ax.annotate("", xy=(-ss_ - 0.004, -0.50), xytext=(-ss_ - 0.004, 0.22),
                arrowprops=dict(arrowstyle="->", color="black", lw=1.2))
    ax.set_xlabel(r"stress $s(t)$ (slow ramp up, then down)")
    ax.set_ylabel(r"$x(t)$")
    ax.set_title("(a) quasi-static sweep: hysteresis")

    # (b) shock experiment at fixed s inside the bistable band
    ax = axes[1]
    s_fix = 0.0
    eq = equilibria(s_fix, BETA)
    x_calm, x_unst = eq[0], eq[1]
    T2 = 260.0
    t = np.linspace(0, T2, 2601)
    for dx, c, lab in [(0.9 * (x_unst - x_calm), C["calm"], "small shock (returns)"),
                       (1.15 * (x_unst - x_calm), C["turb"], "large shock (switches)")]:
        s_arr = np.full_like(t, s_fix)
        x = rk45_path(x_calm + dx, t, s_arr, KAPPA, BETA)
        ax.plot(t, 100 * SBAR * np.exp(x), color=c, label=lab)
    ax.axhline(100 * SBAR * np.exp(eq[0]), color=C["calm"], lw=0.9, ls=":")
    ax.axhline(100 * SBAR * np.exp(eq[2]), color=C["turb"], lw=0.9, ls=":")
    ax.axhline(100 * SBAR * np.exp(x_unst), color=C["unst"], lw=0.9, ls="--")
    ax.text(4, 100 * SBAR * np.exp(x_unst) + 0.6, "unstable threshold",
            fontsize=7.5, color=C["unst"], ha="left")
    ax.set_xlabel(r"$t$ (days)"); ax.set_ylabel(r"$\sigma(t)$ (%)")
    ax.set_title(fr"(b) shocks at $s=0$ (bistable)")
    ax.legend(frameon=False, fontsize=7.5, loc="center right")
    save(fig, "fig5_experiments")


# ================================================================ Fig 6
# Fit vs data (handoff to Results) + COVID zoom
def fig_fit():
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 4.6), constrained_layout=True)
    ax = axes[0]
    ax.plot(data.index, 100 * data["rv"], color=C["data"], lw=0.7,
            label="observed realized vol")
    ax.plot(model_df.index, 100 * model_df["sigma_model"], color=C["turb"],
            lw=1.0, alpha=0.9, label="model")
    ax.axvline(pd.Timestamp(SPLIT), color="black", lw=0.9, ls=":")
    ax.text(pd.Timestamp("2021-06-01"), 88, "test", fontsize=8)
    ax.text(pd.Timestamp("2017-06-01"), 88, "train", fontsize=8, ha="right")
    ax.set_ylabel("volatility (%)")
    ax.set_title("model vs observed volatility, 1990–2024")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    zoom = slice("2019-10-01", "2021-06-30")
    d = data.loc[zoom]; m = model_df.loc[zoom]
    ax.plot(d.index, 100 * d["rv"], color=C["data"], lw=1.2,
            label="observed realized vol")
    ax.plot(m.index, 100 * m["sigma_model"], color=C["turb"], lw=1.4,
            label="model")
    sw = m["basin"]
    up = sw[(sw == 1) & (sw.shift(1) == -1)]
    dn = sw[(sw == -1) & (sw.shift(1) == 1)]
    for dte in up.index:
        ax.axvline(dte, color=C["turb"], lw=0.8, alpha=0.5)
    for dte in dn.index:
        ax.axvline(dte, color=C["calm"], lw=0.8, alpha=0.5)
    ax.set_ylabel("volatility (%)")
    ax.set_title("out-of-sample: COVID crash (vertical lines = model fold crossings)")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "fig6_fit")


if __name__ == "__main__":
    fig_model()
    fig_bifurcation()
    fig_numerics()
    fig_data()
    fig_experiments()
    fig_fit()
