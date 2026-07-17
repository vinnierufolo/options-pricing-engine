"""Analytic Greeks under Black-Scholes-Merton.

Conventions
-----------
* All Greeks are in *natural* units: vega per 1.00 of volatility, rho per
  1.00 of rate, theta per year of calendar time. Market convention rescales
  these for display (vega/rho per 1%, theta per day); ``greeks_table`` shows
  both.
* Theta is dPrice/dt (calendar time), i.e. minus the derivative with respect
  to time-to-expiry, so it is negative for most long option positions.
* Where the model is degenerate (T<=0 or sigma<=0) the functions return 0.0;
  Greeks are not meaningfully defined there.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from .black_scholes import d1_d2


def _degenerate_mask(T, sigma):
    T, sigma = np.asarray(T, dtype=float), np.asarray(sigma, dtype=float)
    return (T <= 0) | (sigma <= 0)


def _finish(mask, value):
    out = np.where(mask, 0.0, value)
    return float(out) if out.ndim == 0 else out


def delta(S, K, T, r, sigma, q=0.0, kind="call"):
    d1, _ = d1_d2(S, K, T, r, sigma, q)
    disc = np.exp(-np.asarray(q, float) * np.asarray(T, float))
    with np.errstate(invalid="ignore"):
        val = disc * norm.cdf(d1) if kind == "call" else -disc * norm.cdf(-d1)
    return _finish(_degenerate_mask(T, sigma), val)


def gamma(S, K, T, r, sigma, q=0.0):
    d1, _ = d1_d2(S, K, T, r, sigma, q)
    S, T, sigma, q = (np.asarray(x, float) for x in (S, T, sigma, q))
    with np.errstate(invalid="ignore", divide="ignore"):
        val = np.exp(-q * T) * norm.pdf(d1) / (S * sigma * np.sqrt(T))
    return _finish(_degenerate_mask(T, sigma), val)


def vega(S, K, T, r, sigma, q=0.0):
    """dPrice/dsigma, per 1.00 of volatility."""
    d1, _ = d1_d2(S, K, T, r, sigma, q)
    S, T, q = (np.asarray(x, float) for x in (S, T, q))
    with np.errstate(invalid="ignore"):
        val = S * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T)
    return _finish(_degenerate_mask(T, sigma), val)


def theta(S, K, T, r, sigma, q=0.0, kind="call"):
    """dPrice/dt (calendar time), per year."""
    d1, d2 = d1_d2(S, K, T, r, sigma, q)
    S, K, T, r, sigma, q = (np.asarray(x, float)
                            for x in (S, K, T, r, sigma, q))
    with np.errstate(invalid="ignore", divide="ignore"):
        decay = -S * np.exp(-q * T) * norm.pdf(d1) * sigma / (2 * np.sqrt(T))
        if kind == "call":
            val = (decay
                   - r * K * np.exp(-r * T) * norm.cdf(d2)
                   + q * S * np.exp(-q * T) * norm.cdf(d1))
        else:
            val = (decay
                   + r * K * np.exp(-r * T) * norm.cdf(-d2)
                   - q * S * np.exp(-q * T) * norm.cdf(-d1))
    return _finish(_degenerate_mask(T, sigma), val)


def rho(S, K, T, r, sigma, q=0.0, kind="call"):
    """dPrice/dr, per 1.00 of rate."""
    _, d2 = d1_d2(S, K, T, r, sigma, q)
    K, T, r = (np.asarray(x, float) for x in (K, T, r))
    with np.errstate(invalid="ignore"):
        if kind == "call":
            val = K * T * np.exp(-r * T) * norm.cdf(d2)
        else:
            val = -K * T * np.exp(-r * T) * norm.cdf(-d2)
    return _finish(_degenerate_mask(T, sigma), val)


def greeks_table(S, K, T, r, sigma, q=0.0, kind="call"):
    """All five Greeks, in natural units and market display units."""
    g = {
        "delta": delta(S, K, T, r, sigma, q, kind),
        "gamma": gamma(S, K, T, r, sigma, q),
        "vega": vega(S, K, T, r, sigma, q),
        "theta": theta(S, K, T, r, sigma, q, kind),
        "rho": rho(S, K, T, r, sigma, q, kind),
    }
    g["vega_per_1pct"] = g["vega"] / 100.0
    g["theta_per_day"] = g["theta"] / 365.0
    g["rho_per_1pct"] = g["rho"] / 100.0
    return g
