"""Closed-form Black-Scholes-Merton pricing for European options.

All functions are vectorised: any of S, K, T, r, sigma, q may be NumPy arrays
(broadcastable) or scalars. A continuous dividend yield ``q`` is supported and
defaults to zero.

Degenerate inputs (T <= 0 or sigma <= 0) return the discounted intrinsic
value, which is the correct limit of the formula.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def d1_d2(S, K, T, r, sigma, q=0.0):
    """The two BSM quantiles. Undefined (NaN) where T<=0 or sigma<=0."""
    S, K, T, r, sigma, q = (np.asarray(x, dtype=float)
                            for x in (S, K, T, r, sigma, q))
    with np.errstate(divide="ignore", invalid="ignore"):
        vol_sqrt_t = sigma * np.sqrt(T)
        d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / vol_sqrt_t
        d2 = d1 - vol_sqrt_t
    return d1, d2


def bs_price(S, K, T, r, sigma, q=0.0, kind="call"):
    """European option price under Black-Scholes-Merton.

    Parameters
    ----------
    S, K, T, r, sigma, q : float or array
        Spot, strike, time to expiry in years, continuously compounded
        risk-free rate, volatility, continuous dividend yield.
    kind : {"call", "put"}
    """
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")

    S, K, T, r, sigma, q = (np.asarray(x, dtype=float)
                            for x in (S, K, T, r, sigma, q))
    disc_S = S * np.exp(-q * T)
    disc_K = K * np.exp(-r * T)

    d1, d2 = d1_d2(S, K, T, r, sigma, q)
    with np.errstate(invalid="ignore"):
        if kind == "call":
            formula = disc_S * norm.cdf(d1) - disc_K * norm.cdf(d2)
            intrinsic = np.maximum(disc_S - disc_K, 0.0)
        else:
            formula = disc_K * norm.cdf(-d2) - disc_S * norm.cdf(-d1)
            intrinsic = np.maximum(disc_K - disc_S, 0.0)

    degenerate = (T <= 0) | (sigma <= 0)
    out = np.where(degenerate, intrinsic, formula)
    return float(out) if out.ndim == 0 else out


def bs_call(S, K, T, r, sigma, q=0.0):
    return bs_price(S, K, T, r, sigma, q, kind="call")


def bs_put(S, K, T, r, sigma, q=0.0):
    return bs_price(S, K, T, r, sigma, q, kind="put")
