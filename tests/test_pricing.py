"""Sanity tests for the options engine.

Philosophy: every number should be checkable by an independent method.
Closed form is checked against textbook values and put-call parity; Greeks
are checked analytic-vs-finite-difference; the implied-vol solver is checked
by round-trip; Monte Carlo is checked against the closed form and its error
scaling; the parity regression is checked on a chain whose forward we
planted ourselves.
"""

import numpy as np

from data.option_chain import implied_forward, synthetic_chain
from pricing.black_scholes import bs_call, bs_price, bs_put
from pricing.finite_diff import finite_difference_greeks
from pricing.greeks import delta, gamma, greeks_table, rho, theta, vega
from pricing.implied_vol import implied_vol
from pricing.monte_carlo import mc_price


def test_known_textbook_values():
    # Hull's classic example: S=42, K=40, r=10%, sigma=20%, T=0.5.
    assert abs(bs_call(42, 40, 0.5, 0.10, 0.20) - 4.76) < 0.01
    assert abs(bs_put(42, 40, 0.5, 0.10, 0.20) - 0.81) < 0.01
    # Standard ATM case: S=K=100, r=5%, sigma=20%, T=1.
    assert abs(bs_call(100, 100, 1.0, 0.05, 0.20) - 10.4506) < 1e-3
    assert abs(bs_put(100, 100, 1.0, 0.05, 0.20) - 5.5735) < 1e-3


def test_put_call_parity():
    rng = np.random.default_rng(0)
    for _ in range(200):
        S = rng.uniform(20, 300)
        K = rng.uniform(20, 300)
        T = rng.uniform(0.05, 3.0)
        r = rng.uniform(0.0, 0.10)
        q = rng.uniform(0.0, 0.05)
        sigma = rng.uniform(0.05, 1.0)
        lhs = (bs_price(S, K, T, r, sigma, q, "call")
               - bs_price(S, K, T, r, sigma, q, "put"))
        rhs = S * np.exp(-q * T) - K * np.exp(-r * T)
        assert abs(lhs - rhs) < 1e-9


def test_degenerate_inputs_return_intrinsic():
    assert bs_call(110, 100, 0.0, 0.05, 0.2) == 10.0
    assert bs_put(90, 100, 0.0, 0.05, 0.2) == 10.0
    # sigma = 0 with T > 0: discounted intrinsic on the forward.
    expected = max(110 - 100 * np.exp(-0.05 * 1.0), 0.0)
    assert abs(bs_call(110, 100, 1.0, 0.05, 0.0) - expected) < 1e-12


def test_analytic_greeks_match_known_values():
    args = (100, 100, 1.0, 0.05, 0.20)
    assert abs(delta(*args, kind="call") - 0.6368) < 1e-3
    assert abs(gamma(*args) - 0.018762) < 1e-4
    assert abs(vega(*args) - 37.524) < 0.05
    assert abs(theta(*args, kind="call") - (-6.414)) < 0.01
    assert abs(rho(*args, kind="call") - 53.232) < 0.05


def test_finite_difference_matches_analytic():
    for kind in ("call", "put"):
        args = dict(S=105.0, K=100.0, T=0.75, r=0.03, sigma=0.25, q=0.01,
                    kind=kind)
        fd = finite_difference_greeks(bs_price, **args)
        an = greeks_table(**args)
        for g in ("delta", "gamma", "vega", "theta", "rho"):
            assert abs(fd[g] - an[g]) < 1e-4, f"{kind} {g}"


def test_implied_vol_round_trip():
    rng = np.random.default_rng(1)
    for _ in range(100):
        S = 100.0
        K = rng.uniform(70, 130)
        T = rng.uniform(0.05, 2.0)
        r = rng.uniform(0.0, 0.08)
        sigma_true = rng.uniform(0.05, 1.5)
        kind = "call" if rng.random() < 0.5 else "put"
        price = bs_price(S, K, T, r, sigma_true, 0.0, kind)
        intrinsic = (max(S - K * np.exp(-r * T), 0.0) if kind == "call"
                     else max(K * np.exp(-r * T) - S, 0.0))
        if price < 1e-6 or price - intrinsic < 1e-8:
            # Zero price or zero time value carries no vol information;
            # the solver correctly returns NaN for these.
            continue
        recovered = implied_vol(price, S, K, T, r, 0.0, kind)
        assert abs(float(recovered) - sigma_true) < 1e-6


def test_implied_vol_rejects_arbitrage_violations():
    # A call below intrinsic value has no BSM-consistent volatility.
    assert np.isnan(float(implied_vol(5.0, 110, 100, 0.5, 0.05, 0.0,
                                      "call")))


def test_mc_agrees_with_bsm_within_error():
    analytic = bs_call(100, 100, 1.0, 0.05, 0.20)
    mc, se = mc_price(100, 100, 1.0, 0.05, 0.20, n_paths=400_000,
                      antithetic=True, seed=123)
    assert abs(mc - analytic) < 4 * se


def test_mc_stderr_scales_as_inverse_sqrt_n():
    _, se_small = mc_price(100, 100, 1.0, 0.05, 0.20, n_paths=10_000,
                           antithetic=False, seed=5)
    _, se_big = mc_price(100, 100, 1.0, 0.05, 0.20, n_paths=40_000,
                         antithetic=False, seed=5)
    assert abs(se_small / se_big - 2.0) < 0.15  # 4x paths -> half the error


def test_antithetic_reduces_stderr():
    _, se_plain = mc_price(100, 100, 1.0, 0.05, 0.20, n_paths=100_000,
                           antithetic=False, seed=9)
    _, se_anti = mc_price(100, 100, 1.0, 0.05, 0.20, n_paths=100_000,
                          antithetic=True, seed=9)
    assert se_anti < se_plain


def test_parity_regression_recovers_planted_forward():
    chain = synthetic_chain(noise=0.0)
    F, r_imp, q_imp = implied_forward(chain, fallback_r=0.04)
    F_true = chain.spot * np.exp(0.04 * chain.T)
    assert abs(F / F_true - 1.0) < 0.005
    assert abs(q_imp) < 0.01


def test_smile_recovered_from_synthetic_chain():
    from data.option_chain import true_smile
    chain = synthetic_chain(noise=0.0)
    F, r_imp, q_imp = implied_forward(chain, fallback_r=0.04)
    df = chain.df
    iv = implied_vol(df["mid"].to_numpy(), chain.spot,
                     df["strike"].to_numpy(), chain.T, r_imp, q_imp,
                     df["type"].to_numpy())
    truth = true_smile(np.log(df["strike"].to_numpy() / F))
    ok = ~np.isnan(iv)
    assert ok.mean() > 0.8
    # Rounding quotes to the cent limits achievable precision.
    assert np.nanmean(np.abs(iv[ok] - truth[ok])) < 0.015
