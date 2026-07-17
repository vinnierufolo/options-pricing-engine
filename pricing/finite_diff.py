"""Finite-difference (bump-and-reprice) Greeks.

This module is deliberately pricer-agnostic: it differentiates *any* pricing
function with the signature ``pricer(S, K, T, r, sigma, q, kind, **kw)`` by
central differences. Pointed at the closed-form BSM pricer it should agree
with the analytic Greeks to ~1e-5 or better; pointed at the Monte Carlo
pricer it demonstrates two practical lessons:

1. Use common random numbers -- pass a fixed ``seed`` so the up-bump and
   down-bump share the same randomness. Otherwise the difference of two
   noisy estimates is dominated by noise.
2. Even with common random numbers, second derivatives (gamma) of a Monte
   Carlo estimator are rough, because dividing a small noisy difference by
   h^2 amplifies whatever noise remains.
"""

from __future__ import annotations


def _price(pricer, base, **overrides):
    args = dict(base)
    args.update(overrides)
    out = pricer(**args)
    # Tolerate pricers that return (price, stderr) tuples, e.g. mc_price.
    return out[0] if isinstance(out, tuple) else out


def finite_difference_greeks(pricer, S, K, T, r, sigma, q=0.0, kind="call",
                             dS=None, dsigma=1e-4, dT=1e-5, dr=1e-5,
                             **pricer_kwargs):
    """Delta, gamma, vega, theta, rho by central differences.

    ``pricer_kwargs`` are forwarded to the pricer on every call -- for a
    Monte Carlo pricer, pass ``n_paths`` and a fixed ``seed`` here so all
    bumped evaluations share common random numbers.
    """
    if dS is None:
        dS = S * 1e-4

    base = dict(S=S, K=K, T=T, r=r, sigma=sigma, q=q, kind=kind,
                **pricer_kwargs)
    p0 = _price(pricer, base)
    p_s_up = _price(pricer, base, S=S + dS)
    p_s_dn = _price(pricer, base, S=S - dS)

    return {
        "delta": (p_s_up - p_s_dn) / (2 * dS),
        "gamma": (p_s_up - 2 * p0 + p_s_dn) / dS**2,
        "vega": (_price(pricer, base, sigma=sigma + dsigma)
                 - _price(pricer, base, sigma=sigma - dsigma)) / (2 * dsigma),
        # theta is dPrice/dt in calendar time = -dPrice/dT (time to expiry)
        "theta": -(_price(pricer, base, T=T + dT)
                   - _price(pricer, base, T=T - dT)) / (2 * dT),
        "rho": (_price(pricer, base, r=r + dr)
                - _price(pricer, base, r=r - dr)) / (2 * dr),
    }
