# Interview defence notes

The five questions from the roadmap brief, answered with reference to this
codebase. Superdays test exactly this material; be able to reproduce each
argument on a whiteboard.

## 1. Sketch the risk-neutral pricing argument

The real-world drift of the stock never appears in the BSM formula, and the
reason is hedging. Hold an option and continuously trade the underlying to
keep the combined position delta-neutral; over an instant, the hedged
portfolio's change has no exposure to the random move dW, so it must earn
exactly the risk-free rate — otherwise there is an arbitrage against a bond.
Working through that argument (Itô's lemma on the option value, then
eliminating the dW term with the hedge) forces the option to satisfy a PDE
in which the stock's true drift μ has been replaced by r.

The probabilistic restatement: there exists an equivalent "risk-neutral"
measure under which every asset drifts at r, and today's price is the
discounted expected payoff under *that* measure — not the real one. That is
exactly what `pricing/monte_carlo.py` simulates: terminal prices with drift
(r − q − σ²/2), never μ. The one-sentence version: **the price is set by the
cost of manufacturing the payoff via hedging, and the hedge does not care
about the drift.**

## 2. Put-call parity — and using it to check your own pricer

For European options on the same strike and expiry:

    C − P = S e^{−qT} − K e^{−rT}

It follows from a static portfolio argument (long call, short put replicates
a forward) and needs no model at all — which is what makes it a perfect
validator: any pricing engine, however exotic, must satisfy it or it admits
arbitrage. This repo uses parity twice. First,
`tests/test_pricing.py::test_put_call_parity` checks the closed form against
it across 200 random parameter sets to 1e-9. Second, and more interestingly,
`data/option_chain.py::implied_forward` runs parity in reverse on market
quotes: C − P is linear in K with slope −e^{−rT} and intercept e^{−rT}F, so a
regression across strikes recovers the discount factor and the forward from
the option market itself — no dividend assumption required.

## 3. The sign and intuition of every Greek

**Delta** (∂V/∂S): call in [0,1], put in [−1,0]. It is (approximately) the
hedge ratio and, loosely, the risk-neutral probability-weighted moneyness;
ATM calls sit near 0.5 and delta steepens toward expiry into a step
function.

**Gamma** (∂²V/∂S²): positive for long options, both kinds. It is the
convexity — how fast your delta changes — and it concentrates ATM and near
expiry. Long gamma means rebalancing profits from realised movement; the
price of that is theta.

**Vega** (∂V/∂σ): positive for long options, both kinds. More volatility
widens the terminal distribution, and the option's asymmetric payoff (keep
the upside, cap the downside at zero) means width is value. Peaks ATM and
grows with √T.

**Theta** (∂V/∂t): negative for most long option positions — optionality is
a wasting asset, and gamma is what you are paying for. (Exceptions exist,
e.g. deep-ITM European puts, where unwinding the discount on K can dominate.)

**Rho** (∂V/∂r): positive for calls, negative for puts. Higher rates raise
the forward and shrink the present value of the strike — both help the call
and hurt the put.

The signs are not memorised here — they fall out of
`tests/test_pricing.py::test_finite_difference_matches_analytic`, which
verifies every one of them numerically for both kinds.

## 4. Why Monte Carlo error shrinks as O(1/√N) — and one variance-reduction trick

The MC estimate is a sample mean of i.i.d. discounted payoffs. By the
central limit theorem the sample mean's standard deviation is
σ_payoff / √N: to halve the error you must quadruple the paths. That
constant σ_payoff is exactly what `mc_price` reports as the standard error,
and `results/convergence.png` shows the measured error tracking the 1/√N
guide across four orders of magnitude of N.

**Antithetic variates** attack σ_payoff instead of N: simulate pairs (Z, −Z)
and average each pair's payoff. The payoff is monotone in Z, so the two
halves are negatively correlated and the pair-mean has lower variance than
two independent draws — same path budget, smaller constant. One subtlety
this repo gets right: the standard error must then be computed over the
pair-means; computing it over the raw payoffs would ignore the correlation
and overstate the precision.

## 5. Implied vs realised volatility — and why a smile exists at all

**Realised** volatility is backward-looking: the standard deviation the
underlying actually printed. **Implied** volatility is forward-looking: the
σ that makes the BSM price match the market price — the market's price of
future variance, plus risk premium. They need not agree, and the gap
(variance risk premium) is itself traded.

If BSM were the true model, every strike would imply the same σ. It does
not: plotting implied vol against strike gives a smile/skew
(`results/smile.png`). The smile exists because the lognormal assumption is
wrong in ways the market prices: return distributions have fat tails and
(for equities) a heavy left tail; volatility is stochastic and rises when
prices fall (the leverage effect); and there is structural demand for crash
protection, bidding up low-strike puts. Historically the equity index skew
appears in earnest after October 1987 — the market learned that crashes are
possible and has charged for them since. The smile is therefore best read
not as a flaw in the market but as the market correcting the model:
implied vol is the wrong number to plug into the wrong formula to get the
right price.

## Walking the code in an interview

Be ready to open, in order: `pricing/black_scholes.py` (derive d1/d2 and
the degenerate-input limits), `pricing/monte_carlo.py` (why terminal-price
simulation suffices for European payoffs, and how the antithetic standard
error is computed), `pricing/implied_vol.py` (why Newton needs vega and
where it fails, hence the Brent fallback), and
`data/option_chain.py::implied_forward` (the parity regression). If you can
reproduce the parity argument and the CLT scaling on a whiteboard, the rest
follows.
