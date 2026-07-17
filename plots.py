"""Figure generation for the options engine."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless-safe

import matplotlib.pyplot as plt
import numpy as np

from pricing.black_scholes import bs_price
from pricing.greeks import delta


def plot_convergence(df, params_label, out_path):
    """Log-log plot of |MC - BSM| against N, plain vs antithetic."""
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.loglog(df["n_paths"], df["err_plain"], "o-", label="plain MC",
              lw=1.4)
    ax.loglog(df["n_paths"], df["err_antithetic"], "s-",
              label="antithetic MC", lw=1.4)

    # O(1/sqrt(N)) guide, anchored on the first plain-MC point.
    n = df["n_paths"].to_numpy(dtype=float)
    guide = df["err_plain"].iloc[0] * np.sqrt(n[0] / n)
    ax.loglog(n, guide, "k--", alpha=0.6, label=r"$O(1/\sqrt{N})$ guide")

    ax.set_xlabel("Number of paths N")
    ax.set_ylabel("mean |MC price − BSM price|")
    ax.set_title(f"Monte Carlo convergence — {params_label}")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_smile(chain_df, spot, forward, expiry, ticker, out_path,
               synthetic=False, true_vol=None):
    """Implied volatility against strike, calls and puts separately."""
    fig, ax = plt.subplots(figsize=(9, 6))
    for kind, marker, colour in (("call", "o", "tab:blue"),
                                 ("put", "^", "tab:orange")):
        sub = chain_df[(chain_df["type"] == kind) & chain_df["iv"].notna()]
        ax.plot(sub["strike"], sub["iv"] * 100, marker, ms=5,
                color=colour, label=f"{kind}s", alpha=0.85)

    if true_vol is not None:
        ax.plot(true_vol["strike"], true_vol["true_vol"] * 100, "k-",
                lw=1.2, alpha=0.7, label="planted (true) smile")

    ax.axvline(forward, color="grey", ls="--", alpha=0.7,
               label=f"forward ≈ {forward:.2f}")
    title = f"{ticker} implied volatility smile — expiry {expiry}"
    if synthetic:
        title += "   [SYNTHETIC DEMO DATA]"
    ax.set_title(title)
    ax.set_xlabel("Strike")
    ax.set_ylabel("Implied volatility (%)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_sensitivity(out_path, K=100.0, r=0.05, q=0.0):
    """2x2 panels: how a call's value moves with spot, vol and expiry."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    (ax_ps, ax_ds), (ax_pv, ax_pt) = axes

    spots = np.linspace(50, 150, 300)
    for sigma in (0.10, 0.20, 0.40):
        ax_ps.plot(spots, bs_price(spots, K, 0.5, r, sigma, q, "call"),
                   label=f"σ = {sigma:.0%}")
        ax_ds.plot(spots, delta(spots, K, 0.5, r, sigma, q, "call"),
                   label=f"σ = {sigma:.0%}")
    ax_ps.plot(spots, np.maximum(spots - K, 0), "k--", alpha=0.5,
               label="intrinsic")
    ax_ps.set_title("Call price vs spot (T = 0.5y)")
    ax_ps.set_xlabel("Spot")
    ax_ps.set_ylabel("Price")
    ax_ds.set_title("Call delta vs spot (T = 0.5y)")
    ax_ds.set_xlabel("Spot")
    ax_ds.set_ylabel("Delta")

    vols = np.linspace(0.01, 0.8, 300)
    for T in (0.05, 0.25, 1.0):
        ax_pv.plot(vols * 100, bs_price(K, K, T, r, vols, q, "call"),
                   label=f"T = {T:g}y")
    ax_pv.set_title("ATM call price vs volatility")
    ax_pv.set_xlabel("Volatility (%)")
    ax_pv.set_ylabel("Price")

    expiries = np.linspace(0.005, 2.0, 300)
    for strike, label in ((90, "ITM (K=90)"), (100, "ATM (K=100)"),
                          (110, "OTM (K=110)")):
        ax_pt.plot(expiries, bs_price(100, strike, expiries, r, 0.2, q,
                                      "call"), label=label)
    ax_pt.set_title("Call price vs time to expiry (σ = 20%)")
    ax_pt.set_xlabel("Time to expiry (years)")
    ax_pt.set_ylabel("Price")

    for ax in axes.flat:
        ax.legend()
        ax.grid(alpha=0.3)
    fig.suptitle("Black-Scholes sensitivities", y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
