Options Pricing & Greeks Engine

A Python engine for pricing European options: closed-form Black-Scholes-Merton,
a Monte Carlo pricer under geometric Brownian motion, analytical and
finite-difference Greeks, and a Newton-Raphson implied volatility solver 
– validated end-to-end against real option chains, with the implied smile
extracted using a put-call-parity-implied forward.

## Design rationale

**Every number is checked by an independent method.** Closed form is verified
against textbook values and put-call parity; Greeks are verified
analytic-versus-finite-difference; Monte Carlo is verified against the closed
form and its own error scaling; the implied-vol solver is verified by
round-trip and by recovering a *planted* smile from a synthetic chain. A
pricer that can only be checked against itself has not been checked.

**A Monte Carlo price without an error bar is meaningless.** The MC pricer
returns its standard error alongside the price, and the standard error is
computed correctly under antithetic sampling (over pair-means, not raw
payoffs — using raw payoffs would overstate precision).

**The finite-difference engine is independent of the choice of pricing.** The engine utilizes central differences to derive the Greeks for any pricing function, thereby the same code is used to derive Greeks both from the closed form (which is in agreement with the analytic to ~1e-7) and from the Monte Carlo pricer using common random numbers - thus, illustrating the importance of CRN and the difficulty of second derivatives of a noisy estimator.

**The forward is not an assumption, but rather the market.** The equation for put-call parity, C − P = e^{-rT}(F − K), is linear in the strike variable: Using the regression model C − P on K over the chain, we can yield the slope which produces the discount factor, and the intercept which yields the forward, thus avoiding any assumptions about the dividend yield.

## Findings

### Monty Carlo convergence — O(1/√N), and the profit of using antithetic variates

![Mountain Carlo convergence](results/convergence.png)

The mean absolute pricing error in relation to the closed-form for an ATM call (S=K=100, T=1y, σ=20%), was determined by averaging through various independent seeds at each step of N. Both mechanisms systematically follow the guide of O(1/√N); the antithetic sampling remains consistently beneath plain MC with the same amount of path count.

### Implied volatility smile

![Implied volatility smile](results/smile.png)

The synthetic runs are watermarked in the plot title, and real-chain runs
(`python run_analysis.py`) with live market data overwrite it. The recovered implied vols on the synthetic chain follow the planted smile closely except for the noise floor that is imposed by the cent-rounded quotes, which is the actual point: if the solver could not return a smile that we planted ourselves it would be broken.
### Validation: closed form vs Monte Carlo (200,000 paths, seed 42)

This is a table showcasing various data entries pertaining to the options in different parameters and the changes among them. | kind | K | T | BSM | MC | MC stderr | z |
|---|---|---|---|---|---|---|
| call | 90 | 0.25 | 11.6701 | 11.6820 | 0.0064 | 1.87 |
| call | 90 | 1.00 | 16.6994 | 16.7309 | 0.0198 | 1.59 |
| call | 100 | 0.25 | 4.6150 | 4.6249 | 0.0107 | 0.93 |
| call | 100 | 1.00 | 10.4506 | 10.4763 | 0.0234 | 1.10 |
| call | 110 | 0.25 | 1.1911 | 1.2042 | 0.0073 | 1.80 |
| call | 110 | 1.00 | 6.0401 | 6.0684 | 0.0224 | 1.26 |
| put | 90 | 0.25 | 0.5521 | 0.5603 | 0.0041 | 1.97 |
| put | 90 | 1.00 | 2.3101 | 2.3265 | 0.0109 | 1.51 |
| put | 100 | 0.25 | 3.3728 | 3.3789 | 0.0085 | 0.72 |
| put | 100 | 1.00 | 5.5735 | 5.5842 | 0.0149 | 0.72 |
| put | 110 | 0.25 | 9.8247 | 9.8340 | 0.0050 | 1.85 |
| put | 110 | 1.00 | 10.6753 | 10.6886 | 0.0137 | 0.96 |

All divergences are a function of the two standard errors. The deviations co-move in the same manner because the entire grid uses one seed (common random numbers), which is standard and not a bug.

### Greeks: analytic vs finite difference (ATM call, S=K=100, T=1y, σ=20%)

| greek | analytic | FD on closed form | abs error | FD on MC (CRN, 1m paths) |
|---|---|---|---|---|
| delta | 0.636831 | 0.636831 | 8.6e-09 | 0.6368 |
| gamma | 0.018762 | 0.018762 | 2.7e-10 | 0.0187 |
| vega | 37.524035 | 37.524034 | 3.0e-07 | 37.5646 |
| theta | −6.414028 | −6.414028 | 1.6e-10 | −6.4181 |
| rho | 53.232482 | 53.232482 | 8.3e-09 | 53.2312 |

Vega and rho are per 1.00 of vol/rate; theta is per year of calendar time
(market convention divides by 100 and 365 respectively — `greeks_table`
reports both).

### Sensitivities

![Sensitivity panels](results/sensitivity.png)

For a live version, `python interactive_explorer.py` opens the same curves of σ, T, r and K with sliders.

## Project structure

```plaintext
├── pricing/
│   ├── black_scholes.py   # closed-form BSM, vectorized, dividend yield q
│   ├── greeks.py          # analytic Delta, Gamma, Vega, Theta, Rho
│   ├── monte_carlo.py     # GBM terminal-price MC + antithetic + stderr
│   ├── finite_diff.py     # pricer-agnostic bump-and-reprice Greeks
│   └── implied_vol.py     # Newton-Raphson with Brent fallback
├── data/
│   └── option_chain.py    # yfinance chain fetch + cache, synthetic chain,
│                          # parity-implied forward
├── plots.py               #