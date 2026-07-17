#!/usr/bin/env python3
"""Interactive explorer: option value against spot, with live sliders.

Run locally with a GUI backend:

    python interactive_explorer.py

Sliders control volatility, time to expiry, the risk-free rate and the
strike; the call and put value curves (and their intrinsic values) update
live. Watching time value melt as T -> 0, or the curves straighten as
sigma -> 0, is the fastest way to build Greeks intuition.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Slider

from pricing.black_scholes import bs_price

S_AXIS = np.linspace(20, 200, 500)
INIT = dict(K=100.0, T=0.5, r=0.05, sigma=0.20)


def main():
    fig, ax = plt.subplots(figsize=(10, 7))
    fig.subplots_adjust(bottom=0.32)

    call_line, = ax.plot(S_AXIS, bs_price(S_AXIS, INIT["K"], INIT["T"],
                                          INIT["r"], INIT["sigma"],
                                          kind="call"),
                         lw=2, label="call value")
    put_line, = ax.plot(S_AXIS, bs_price(S_AXIS, INIT["K"], INIT["T"],
                                         INIT["r"], INIT["sigma"],
                                         kind="put"),
                        lw=2, label="put value")
    call_intr, = ax.plot(S_AXIS, np.maximum(S_AXIS - INIT["K"], 0), "--",
                         color="tab:blue", alpha=0.45,
                         label="call intrinsic")
    put_intr, = ax.plot(S_AXIS, np.maximum(INIT["K"] - S_AXIS, 0), "--",
                        color="tab:orange", alpha=0.45,
                        label="put intrinsic")

    ax.set_xlabel("Spot price")
    ax.set_ylabel("Option value")
    ax.set_title("Black-Scholes value vs spot")
    ax.legend(loc="upper center")
    ax.grid(alpha=0.3)

    sliders = {}
    specs = [("sigma", "Volatility σ", 0.01, 1.00, INIT["sigma"]),
             ("T", "Time to expiry T (y)", 0.01, 2.00, INIT["T"]),
             ("r", "Rate r", 0.00, 0.10, INIT["r"]),
             ("K", "Strike K", 20.0, 180.0, INIT["K"])]
    for i, (key, label, lo, hi, init) in enumerate(specs):
        s_ax = fig.add_axes([0.15, 0.22 - i * 0.05, 0.7, 0.03])
        sliders[key] = Slider(s_ax, label, lo, hi, valinit=init)

    def update(_):
        sigma, T = sliders["sigma"].val, sliders["T"].val
        r, K = sliders["r"].val, sliders["K"].val
        call_line.set_ydata(bs_price(S_AXIS, K, T, r, sigma, kind="call"))
        put_line.set_ydata(bs_price(S_AXIS, K, T, r, sigma, kind="put"))
        call_intr.set_ydata(np.maximum(S_AXIS - K, 0))
        put_intr.set_ydata(np.maximum(K - S_AXIS, 0))
        ax.relim()
        ax.autoscale_view()
        fig.canvas.draw_idle()

    for s in sliders.values():
        s.on_changed(update)

    plt.show()


if __name__ == "__main__":
    main()
