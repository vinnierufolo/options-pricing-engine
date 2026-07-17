"""Option chain data layer.

Three jobs:

1. ``fetch_chain`` -- pull a real option chain via yfinance for one liquid
   ticker, compute mid prices, and cache to CSV so repeat runs are instant.
2. ``synthetic_chain`` -- generate a chain from a known volatility smile, for
   offline demos and for testing the implied-vol pipeline end to end (if the
   solver cannot recover a smile we planted ourselves, it is broken).
3. ``implied_forward`` -- estimate the forward price and discount factor from
   put-call parity. Parity says C - P = e^{-rT} (F - K), which is *linear in
   K*: regressing (C - P) on K across strikes gives the discount factor from
   the slope and the forward from the intercept. This sidesteps having to
   know the dividend yield, and doubles as a sanity check on the quotes.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from pricing.black_scholes import bs_price


@dataclass
class ChainData:
    ticker: str
    spot: float
    expiry: str          # ISO date string
    T: float             # years to expiry
    df: pd.DataFrame     # columns: type, strike, bid, ask, mid, ...
    synthetic: bool = False
    true_vol: pd.DataFrame | None = field(default=None, repr=False)


# --------------------------------------------------------------------------
# Real data
# --------------------------------------------------------------------------

def fetch_chain(ticker: str, min_days: int = 20,
                cache_dir: str = "data/cache",
                refresh: bool = False) -> ChainData:
    """Fetch the nearest option chain at least ``min_days`` out, with caching."""
    os.makedirs(cache_dir, exist_ok=True)
    meta_path = os.path.join(cache_dir, f"{ticker}_chain_meta.json")
    csv_path = os.path.join(cache_dir, f"{ticker}_chain.csv")

    if os.path.exists(meta_path) and os.path.exists(csv_path) and not refresh:
        with open(meta_path) as fh:
            meta = json.load(fh)
        df = pd.read_csv(csv_path)
        return ChainData(ticker, meta["spot"], meta["expiry"], meta["T"], df)

    import yfinance as yf  # lazy import; offline runs use synthetic_chain

    tk = yf.Ticker(ticker)
    try:
        spot = float(tk.fast_info["last_price"])
    except Exception:  # noqa: BLE001 - fast_info can be flaky
        spot = float(tk.history(period="1d")["Close"].iloc[-1])

    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    expiry = None
    for exp in tk.options:
        days = (pd.Timestamp(exp) - now).days
        if days >= min_days:
            expiry, T = exp, days / 365.0
            break
    if expiry is None:
        raise RuntimeError(f"No expiry at least {min_days} days out "
                           f"for {ticker!r}")

    oc = tk.option_chain(expiry)
    frames = []
    for kind, raw in (("call", oc.calls), ("put", oc.puts)):
        f = raw[["strike", "bid", "ask", "lastPrice", "volume",
                 "openInterest", "impliedVolatility"]].copy()
        f["type"] = kind
        frames.append(f)
    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={"impliedVolatility": "iv_yahoo"})

    both_sided = (df["bid"] > 0) & (df["ask"] > 0)
    df["mid"] = np.where(both_sided, (df["bid"] + df["ask"]) / 2,
                         df["lastPrice"])
    df = df[df["mid"] > 0.01].reset_index(drop=True)

    df.to_csv(csv_path, index=False)
    with open(meta_path, "w") as fh:
        json.dump({"spot": spot, "expiry": expiry, "T": T,
                   "fetched": str(now)}, fh)
    return ChainData(ticker, spot, expiry, T, df)


# --------------------------------------------------------------------------
# Synthetic data
# --------------------------------------------------------------------------

def true_smile(log_moneyness, atm_vol=0.22, skew=-0.35, curvature=0.9):
    """A planted equity-style smile: quadratic in log-moneyness ln(K/F).

    Negative skew means low strikes trade at higher implied vol than high
    strikes, which is the empirical shape for equity indices.
    """
    vol = atm_vol + skew * log_moneyness + curvature * log_moneyness**2
    return np.maximum(vol, 0.06)


def synthetic_chain(ticker: str = "DEMO", spot: float = 100.0,
                    days: int = 45, r: float = 0.04,
                    noise: float = 0.02, seed: int = 7) -> ChainData:
    """Generate a chain from a known smile (q = 0), with quote noise."""
    rng = np.random.default_rng(seed)
    T = days / 365.0
    F = spot * np.exp(r * T)
    strikes = np.round(spot * np.arange(0.75, 1.2501, 0.025), 2)
    logm = np.log(strikes / F)
    vols = true_smile(logm)

    rows = []
    for kind in ("call", "put"):
        fair = bs_price(spot, strikes, T, r, vols, 0.0, kind)
        lower = (np.maximum(spot - strikes * np.exp(-r * T), 0.0)
                 if kind == "call"
                 else np.maximum(strikes * np.exp(-r * T) - spot, 0.0))
        mids = fair + rng.normal(0.0, noise, size=strikes.size)
        mids = np.round(np.maximum(mids, lower + 0.005), 2)
        for k, m in zip(strikes, mids):
            rows.append({"type": kind, "strike": k, "bid": np.nan,
                         "ask": np.nan, "lastPrice": m, "volume": np.nan,
                         "openInterest": np.nan, "iv_yahoo": np.nan,
                         "mid": m})

    df = pd.DataFrame(rows)
    expiry = str((pd.Timestamp.now() + pd.Timedelta(days=days)).date())
    truth = pd.DataFrame({"strike": strikes, "true_vol": vols})
    return ChainData(ticker, spot, expiry, T, df, synthetic=True,
                     true_vol=truth)


# --------------------------------------------------------------------------
# Put-call parity: implied forward and discount factor
# --------------------------------------------------------------------------

def implied_forward(chain: ChainData, fallback_r: float = 0.04):
    """Estimate (forward, r, q) from put-call parity across strikes.

    Regress (C - P) on K: parity gives slope -e^{-rT} and intercept
    e^{-rT} F. Falls back to F = S e^{rT}, q = 0 if there are too few
    two-sided strikes or the fit is degenerate.
    """
    calls = chain.df[chain.df["type"] == "call"][["strike", "mid"]]
    puts = chain.df[chain.df["type"] == "put"][["strike", "mid"]]
    merged = calls.merge(puts, on="strike", suffixes=("_c", "_p"))

    if len(merged) >= 5:
        slope, intercept = np.polyfit(merged["strike"],
                                      merged["mid_c"] - merged["mid_p"], 1)
        disc = -slope
        if disc > 0:
            F = intercept / disc
            r_imp = -np.log(disc) / chain.T
            q_imp = r_imp - np.log(F / chain.spot) / chain.T
            return float(F), float(r_imp), float(q_imp)

    F = chain.spot * np.exp(fallback_r * chain.T)
    return float(F), float(fallback_r), 0.0
