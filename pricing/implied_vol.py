"""Implied volatility solver.

Primary method is Newton-Raphson on the BSM formula, using the analytic vega
as the derivative:

    sigma_{n+1} = sigma_n - (BSM(sigma_n) - market_price) / vega(sigma_n)

Newton converges quadratically near the root but fails where vega is tiny
(deep in/out of the money) or the iterate escapes sensible bounds, so the
solver falls back to Brent's bracketing method, which is slower but
guaranteed on a valid bracket. Prices outside the no-arbitrage bounds return
NaN rather than a fabricated number.

The starting guess is the Brenner-Subrahmanyam at-the-money approximation
sigma ~ sqrt(2*pi/T) * price / S, clipped to a sane range.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from .black_scholes import bs_price
from .greeks import vega

_SIGMA_LO, _SIGMA_HI = 1e-6, 10.0


def _no_arb_bounds(S, K, T, r, q, kind):
    disc_S, disc_K = S * np.exp(-q * T), K * np.exp(-r * T)
    if kind == "call":
        return max(disc_S - disc_K, 0.0), disc_S
    return max(disc_K - disc_S, 0.0), disc_K


def _implied_vol_scalar(price, S, K, T, r, q=0.0, kind="call",
                        tol=1e-8, max_iter=100):
    if not np.isfinite(price) or T <= 0:
        return np.nan
    lower, upper = _no_arb_bounds(S, K, T, r, q, kind)
    if price <= lower + 1e-12 or price >= upper - 1e-12:
        return np.nan  # outside (or on) the no-arbitrage bounds

    # Brenner-Subrahmanyam ATM starting guess, clipped.
    x = np.clip(np.sqrt(2 * np.pi / T) * price / S, 0.05, 3.0)

    for _ in range(max_iter):
        diff = bs_price(S, K, T, r, x, q, kind) - price
        if abs(diff) < tol:
            return float(x)
        v = vega(S, K, T, r, x, q)
        if v < 1e-10:
            break  # Newton unreliable; drop to Brent
        x -= diff / v
        if not (_SIGMA_LO < x < _SIGMA_HI):
            break

    f = lambda s: bs_price(S, K, T, r, s, q, kind) - price
    f_lo, f_hi = f(_SIGMA_LO), f(_SIGMA_HI)
    if f_lo * f_hi > 0:
        return np.nan
    return float(brentq(f, _SIGMA_LO, _SIGMA_HI, xtol=tol))


implied_vol = np.vectorize(_implied_vol_scalar,
                           otypes=[float],
                           excluded={"tol", "max_iter"})
implied_vol.__doc__ = ("Vectorised implied volatility: "
                       "implied_vol(price, S, K, T, r, q=0.0, kind='call'). "
                       "Returns NaN where the price violates no-arbitrage "
                       "bounds or no root exists.")
