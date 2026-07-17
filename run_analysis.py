#!/usr/bin/env python3
"""Run the full options-engine analysis and write results/.

Steps
-----
1. Validation table: closed-form BSM vs Monte Carlo (with standard errors)
   across strikes and expiries.
2. Greeks table: analytic vs finite-difference on the closed form, plus
   finite-difference on the Monte Carlo pricer (common random numbers).
3. Convergence study: |MC - BSM| against N, plain vs antithetic, with the
   theoretical O(1/sqrt(N)) guide.
4. Implied-vol smile from an option chain (real via yfinance, or synthetic
   with --synthetic), using a parity-implied forward.
5. Sensitivity panels: price/delta against spot, vol and expiry.

Examples
--------
    python run_analysis.py                      # real SPY chain
    python run_analysis.py --synthetic          # fully offline demo
    python run_analysis.py --ticker AAPL --min-days 30
"""

from __future__ import annotations

import argparse
import os
import shutil

import numpy as np
import pandas as pd

from data.option_chain import fetch_chain, implied_forward, synthetic_chain
from plots import plot_convergence, plot_sensitivity, plot_smile
from pricing.black_scholes import bs_price
from pricing.finite_diff import finite_difference_greeks
from pricing.greeks import greeks_table
from pricing.implied_vol import implied_vol
from pricing.monte_carlo import mc_price

VAL_PARAMS = dict(S=100.0, r=0.05, q=0.0, sigma=0.20)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ticker", default="SPY")
    p.add_argument("--min-days", type=int, default=20,
                   help="use the nearest expiry at least this far out")
    p.add_argument("--rate", type=float, default=0.04,
                   help="fallback risk-free rate if parity fit fails")
    p.add_argument("--synthetic", action="store_true",
                   help="use a generated chain (offline demo/testing)")
    p.add_argument("--refresh", action="store_true",
                   help="re-download the chain, ignoring the cache")
    p.add_argument("--skip-chain", action="store_true",
                   help="run only the model-internal analyses")
    p.add_argument("--mc-paths", type=int, default=200_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="results")
    return p.parse_args()


# --------------------------------------------------------------------------

def validation_table(mc_paths, seed):
    rows = []
    for kind in ("call", "put"):
        for K in (90.0, 100.0, 110.0):
            for T in (0.25, 1.0):
                analytic = bs_price(K=K, T=T, kind=kind, **VAL_PARAMS)
                mc, se = mc_price(K=K, T=T, kind=kind, n_paths=mc_paths,
                                  antithetic=True, seed=seed, **VAL_PARAMS)
                rows.append({
                    "kind": kind, "K": K, "T": T,
                    "bsm": round(analytic, 4), "mc": round(mc, 4),
                    "mc_stderr": round(se, 4),
                    "z_score": round((mc - analytic) / se, 2),
                })
    return pd.DataFrame(rows)


def greeks_comparison(mc_paths, seed):
    args = dict(K=100.0, T=1.0, kind="call", **VAL_PARAMS)
    analytic = greeks_table(**args)
    fd_bsm = finite_difference_greeks(bs_price, **args)
    fd_mc = finite_difference_greeks(
        mc_price, dS=0.5, dsigma=1e-3, dT=1e-3, dr=1e-3,
        n_paths=mc_paths * 5, antithetic=True, seed=seed,
        return_stderr=False, **args)

    rows = []
    for g in ("delta", "gamma", "vega", "theta", "rho"):
        rows.append({
            "greek": g,
            "analytic": round(analytic[g], 6),
            "fd_on_bsm": round(fd_bsm[g], 6),
            "abs_error_bsm": f"{abs(fd_bsm[g] - analytic[g]):.2e}",
            "fd_on_mc_crn": round(fd_mc[g], 4),
        })
    return pd.DataFrame(rows)


def convergence_study(seed):
    """Mean absolute error over independent seeds, per N, per method."""
    args = dict(K=100.0, T=1.0, kind="call", **VAL_PARAMS)
    analytic = bs_price(**args)
    rows = []
    for exponent in range(7, 21):  # 128 ... ~1.05m paths
        n = 2**exponent
        n_seeds = 30 if n <= 2**14 else 10
        for label, anti in (("plain", False), ("antithetic", True)):
            errs = [abs(mc_price(n_paths=n, antithetic=anti,
                                 seed=seed + 1000 * anti + s,
                                 return_stderr=False, **args) - analytic)
                    for s in range(n_seeds)]
            rows.append({"n_paths": n, "method": label,
                         "mean_abs_error": float(np.mean(errs))})
    df = pd.DataFrame(rows).pivot(index="n_paths", columns="method",
                                  values="mean_abs_error").reset_index()
    return df.rename(columns={"plain": "err_plain",
                              "antithetic": "err_antithetic"})


def smile_analysis(args, out_dir):
    if args.synthetic:
        chain = synthetic_chain(seed=args.seed)
    else:
        chain = fetch_chain(args.ticker, min_days=args.min_days,
                            refresh=args.refresh)

    F, r_imp, q_imp = implied_forward(chain, fallback_r=args.rate)
    df = chain.df.copy()
    df["iv"] = implied_vol(df["mid"].to_numpy(), chain.spot,
                           df["strike"].to_numpy(), chain.T, r_imp, q_imp,
                           df["type"].to_numpy())

    csv_path = os.path.join(out_dir, f"{chain.ticker}_chain_with_iv.csv")
    df.to_csv(csv_path, index=False)
    smile_path = os.path.join(out_dir, f"{chain.ticker}_smile.png")
    plot_smile(df, chain.spot, F, chain.expiry, chain.ticker, smile_path,
               synthetic=chain.synthetic, true_vol=chain.true_vol)
    # Stable filename so the README always embeds the most recent smile.
    shutil.copyfile(smile_path, os.path.join(out_dir, "smile.png"))

    n_ok = int(df["iv"].notna().sum())
    print(f"\nSmile: {chain.ticker}  spot={chain.spot:.2f}  "
          f"expiry={chain.expiry} (T={chain.T:.3f}y)")
    print(f"Parity-implied forward={F:.2f}  r={r_imp:.3%}  q={q_imp:.3%}")
    print(f"Implied vols recovered for {n_ok}/{len(df)} quotes "
          f"({len(df) - n_ok} outside no-arbitrage bounds)")
    if chain.synthetic:
        print("NOTE: synthetic chain — plot is watermarked accordingly.")


# --------------------------------------------------------------------------

def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)

    print("=== 1. BSM vs Monte Carlo validation "
          f"(S=100, r=5%, sigma=20%, {args.mc_paths:,} paths) ===")
    val = validation_table(args.mc_paths, args.seed)
    val.to_csv(os.path.join(args.out, "validation.csv"), index=False)
    print(val.to_string(index=False))

    print("\n=== 2. Greeks: analytic vs finite difference ===")
    gk = greeks_comparison(args.mc_paths, args.seed)
    gk.to_csv(os.path.join(args.out, "greeks.csv"), index=False)
    print(gk.to_string(index=False))

    print("\n=== 3. Monte Carlo convergence study ===")
    conv = convergence_study(args.seed)
    conv.to_csv(os.path.join(args.out, "convergence.csv"), index=False)
    plot_convergence(conv, "ATM call, S=K=100, T=1y, σ=20%",
                     os.path.join(args.out, "convergence.png"))
    print(conv.to_string(index=False))

    if not args.skip_chain:
        smile_analysis(args, args.out)

    plot_sensitivity(os.path.join(args.out, "sensitivity.png"))
    print(f"\nPlots and tables written to {args.out}/")


if __name__ == "__main__":
    main()
