"""Monte Carlo pricing of European options under geometric Brownian motion.

Under the risk-neutral measure the terminal price is

    S_T = S * exp((r - q - sigma^2/2) T + sigma sqrt(T) Z),   Z ~ N(0, 1)

so a European payoff can be priced by simulating terminal prices directly
(no path discretisation needed) and discounting the average payoff.

Every price comes with a standard error: by the central limit theorem the
estimator's error shrinks as O(1/sqrt(N)), and the standard error *is* the
constant in front. A Monte Carlo price quoted without its error bar is
meaningless.

Antithetic variates: simulate pairs (Z, -Z) and average each pair's payoff.
Because the payoff is monotone in Z, the two halves are negatively
correlated, so the pair-mean has lower variance than two independent draws.
The standard error is then computed over the pair means (not the raw
payoffs) -- using the raw payoffs would overstate the precision.
"""

from __future__ import annotations

import numpy as np


def _payoff(ST, K, kind):
    if kind == "call":
        return np.maximum(ST - K, 0.0)
    return np.maximum(K - ST, 0.0)


def mc_price(S, K, T, r, sigma, q=0.0, kind="call", n_paths=100_000,
             antithetic=True, seed=None, return_stderr=True):
    """Monte Carlo price of a European option.

    Returns ``(price, stderr)`` by default, or just ``price`` if
    ``return_stderr=False``.
    """
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")
    if n_paths < 2:
        raise ValueError("n_paths must be at least 2")

    rng = np.random.default_rng(seed)
    drift = (r - q - 0.5 * sigma**2) * T
    vol = sigma * np.sqrt(T)
    disc = np.exp(-r * T)

    if antithetic:
        half = n_paths // 2
        z = rng.standard_normal(half)
        st_up = S * np.exp(drift + vol * z)
        st_dn = S * np.exp(drift - vol * z)
        samples = disc * 0.5 * (_payoff(st_up, K, kind)
                                + _payoff(st_dn, K, kind))
    else:
        z = rng.standard_normal(n_paths)
        st = S * np.exp(drift + vol * z)
        samples = disc * _payoff(st, K, kind)

    price = float(samples.mean())
    stderr = float(samples.std(ddof=1) / np.sqrt(len(samples)))
    return (price, stderr) if return_stderr else price
