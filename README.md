# Optimal Market Making Under Inventory Risk

A market maker quotes a bid and an ask all day. Every fill earns part of the spread, but it also leaves the market maker holding inventory that loses money if the price moves. This project simulates that trade-off. It reproduces the classic Avellaneda & Stoikov (2008) model and tests its approximate quoting formula against the **exact optimal solution** (Guéant, Lehalle & Fernandez-Tapia 2013), validated against theory.

**Main findings:**

1. **The paper's results replicate for low and moderate risk aversion, but not for high.** My simulator matches the published tables for γ = 0.01 and 0.1 to within about 2–3% on profit, and closely on risk. It does not match γ = 0.5, and I show why: the approximation's quotes become extreme, so the result depends on simulation details.
2. **The paper's approximation leaves money on the table.** On the mean–variance approximation to certainty equivalent (risk-adjusted P&L), it trails the exact solution by 2.7 at γ = 0.1, 15 at γ = 0.5 and 24 at γ = 1. The cause is over-skewing: at γ = 0.1 it shifts both quotes by 0.40 per unit of inventory, where the exact solution shifts them by 0.05.
3. **The long-horizon closed-form formula is nearly free.** It matches the exact solution to within simulation error at every risk level tested.
4. **The simulator reproduces theory.** As the time step shrinks, its simulated CARA certainty equivalent approaches the analytic certainty equivalent: 64.26 vs 64.13 at the finest step.
5. **The edge is fragile to informed order flow, and robust to modest estimation error.** Adverse selection erodes most of it. Mis-estimating volatility by 2× costs little, and a few thousand observed quotes are enough to calibrate the fill model.

All numbers come from `scripts/run_all.py`. Full tables are in [`reports/RESULTS.md`](reports/RESULTS.md), with CSVs in [`results/`](results/).

---

## The model

| Ingredient | Assumption |
|---|---|
| Mid price | Arithmetic Brownian motion, dS = σ dW |
| Order flow | A quote δ away from the mid is hit at Poisson rate λ(δ) = A e^(−kδ) |
| Objective | Maximise E[−exp(−γ (X_T + q_T S_T))]: CARA utility of terminal wealth |
| Parameters | The paper's: s₀ = 100, T = 1, σ = 2, A = 140, k = 1.5 |

**Avellaneda-Stoikov approximation** (paper eqs. 3.17–3.18):

- Reservation price: r = s − q·γσ²(T − t)
- Total spread: γσ²(T − t) + (2/γ)·ln(1 + γ/k)
- Quotes: r ± spread/2

**Exact solution** (GLFT 2013), with inventory capped at |q| ≤ Q:
- Let α = kγσ²/2 and η = A(1 + γ/k)^−(1 + k/γ).
- Let M be the tridiagonal matrix with M[q,q] = αq² and M[q,q±1] = −η, and set w(t) = exp(−M(T − t))·1.
- Optimal quotes: δ_bid(q) = (1/k)·ln(w_q / w_{q+1}) + (1/γ)·ln(1 + γ/k), and δ_ask is symmetric.
- The optimal certainty equivalent is (1/k)·ln w₀(0). This gives an analytic target to check the simulator against.

**Closed-form approximation** (GLFT, long horizon): δ_bid/ask ≈ (1/γ)·ln(1 + γ/k) ± (2q ± 1)/2 · √(σ²γ/(2kA)·(1 + γ/k)^(1 + k/γ)).

**Simulator.** Following the paper's procedure, at each step of length dt:
1. The strategy posts a bid and an ask.
2. Each side fills with probability λ(δ)·dt.
3. The mid moves by ±σ√dt (binomial, as in the paper) or by a Gaussian increment.

It is vectorised across paths: 10,000 simulated days take about a second.

## Results

### 1. Replicating the paper (1,000 paths, dt = 0.005, as in the paper)

| γ | Strategy | Profit (mine) | Profit (paper) | Std profit (mine / paper) | Std final q (mine / paper) |
|---|---|---|---|---|---|
| 0.01 | Inventory | 68.61 | 66.78 | 9.15 / 8.76 | 5.23 / 4.70 |
| 0.01 | Symmetric | 68.77 | 67.36 | 13.53 / 13.40 | 8.61 / 8.65 |
| 0.1 | Inventory | 64.93 | 62.94 | 6.53 / 5.89 | 2.89 / 2.80 |
| 0.1 | Symmetric | 68.75 | 67.21 | 13.53 / 13.43 | 8.73 / 8.66 |
| 0.5 | Inventory | 48.79 | **33.92** | 5.97 / 4.72 | 2.02 / 1.88 |
| 0.5 | Symmetric | 68.26 | 66.20 | 13.69 / 14.53 | 9.03 / 9.06 |

- **The symmetric strategy matches theory.** Its expected profit has a closed form, 2·n·λ(δ)dt·δ = 68.6 at γ = 0.1, and my simulation hits it. The paper's symmetric profits are about 2% below that formula, so a small difference in implementation is likely. The paper doesn't give enough detail to pin it down.
- **γ = 0.5 does not replicate under either reading of the formula.** The paper's tables report only the constant part of the spread, so I tested both readings: the time-varying spread gives 48.8 and the constant spread gives 24.1, against the paper's 33.9. At this risk aversion the approximation shifts quotes by 2.0 per unit of inventory at the start of the day. With just one unit of inventory, its ask sits 0.42 *below* the mid, and in 7–23% of steps (depending on the reading) a quote is on the wrong side of the mid. Fill probabilities then hit their cap of 1, so results depend on the time step and other implementation details.

![Sample path](reports/figures/fig1_sample_path.png)

![P&L distribution](reports/figures/fig2_pnl_distribution.png)

### 2. The approximation vs the exact optimum (10,000 paths, dt = 0.001)

Risk-adjusted P&L, measured as mean − (γ/2)·variance of P&L:

| γ | Exact (GLFT) | Closed-form | Avellaneda-Stoikov | Symmetric | Analytic optimum |
|---|---|---|---|---|---|
| 0.01 | 67.96 | 67.93 | 67.93 | 67.53 | 67.85 |
| 0.1 | 64.33 | 64.29 | 61.60 | 56.49 | 64.13 |
| 0.25 | 59.93 | 59.89 | 52.25 | 37.26 | 59.73 |
| 0.5 | 53.63 | 53.66 | 38.32 | 2.97 | 53.92 |
| 1.0 | 43.53 | 43.48 | 19.12 | −74.66 | 45.20 |

![Certainty equivalent](reports/figures/fig3_certainty_equivalent.png)

**Why the approximation loses:** Avellaneda & Stoikov derive their quotes from an expansion that is accurate only for small inventory and short horizons. With these parameters, order flow is fast: about 100 fills a day. Inventory therefore mean-reverts quickly, and the optimal skew is small. The approximation's skew, γσ²(T − t), is up to 8× too large at γ = 0.1 and 16× at γ = 0.5. That gives up spread income to reduce a risk that was already small.

![Quotes vs inventory](reports/figures/fig5_quotes_vs_inventory.png)

![Frontier](reports/figures/fig4_frontier.png)

At every level of P&L risk, the exact solution earns more than the approximation (frontier above).

**A note on measuring risk-adjusted P&L.** I report mean − (γ/2)·var rather than the textbook estimate, −(1/γ)·ln mean(e^(−γ·P&L)). When γ·std(P&L) ≫ 1, the textbook estimate is dominated by a few rare bad paths and comes out too high in finite samples. At γ = 1 it reads 50.0 for the exact strategy, above the theoretical maximum of 45.2. Both measures are in [`RESULTS.md`](reports/RESULTS.md). For the inventory-managing strategies at γ ≤ 0.25 they agree to within 0.6. For the symmetric strategy they differ widely, because its heavy losing tail dominates the textbook estimate.

### 3. Validating the simulator against theory

![dt convergence](reports/figures/fig8_dt_convergence.png)

At γ = 0.1, the exact strategy's simulated value converges to the analytic optimum as the step shrinks: 66.32 at dt = 0.01, 64.37 at 0.001, and 64.26 at 0.0005, against 64.13 in theory. The bias at large dt comes from the Bernoulli fill approximation, which allows at most one fill per side per step.

### 4. Adverse selection

Real order flow is partly informed: after the market maker sells, the price tends to rise. I add a jump of η against the market maker after every fill.

![Adverse selection](reports/figures/fig6_adverse_selection.png)

- **η = 0.2** (about a third of the half-spread): the exact strategy's risk-adjusted P&L falls from 64.5 to 53.7. The symmetric strategy's turns sharply negative (−55.9), because its unmanaged inventory is exposed to the drift that informed flow creates.
- **The obvious fix barely helps.** Widening both quotes by η makes no measurable difference up to η = 0.2 and recovers only 1.4 at η = 0.4. Pricing adverse selection properly needs it inside the optimisation, not an add-on spread.

### 5. Calibrating the fill model

A real market maker has to estimate A and k from its own quotes and fills. I fit them by maximum likelihood (Bernoulli likelihood, standard errors from the Fisher information).

![Calibration](reports/figures/fig7_calibration.png)

Estimation error in k shrinks like 1/√n, from 0.16 RMSE at 1,000 observations to 0.009 at 300,000. The cost of trading on estimated parameters is small: 0.27 of risk-adjusted P&L on average at 1,000 observations (worst of 15 trials: 1.03), and under 0.1 from 10,000 on.

### 6. Misspecified volatility

When the exact strategy is run with an assumed σ from 1 to 4 (true σ = 2), its risk-adjusted P&L ranges from 63.4 to 64.2. Getting volatility wrong by a factor of 2 costs about 1%: the optimum is flat.

## Limitations

- **Simulated, not real, order flow.** Fills are Poisson in the quote's distance from the mid. There is no queue position, tick size, latency, fees, or order-book dynamics.
- **A single asset with arithmetic Brownian motion.** There are no jumps, no volatility clustering, and no correlation with other inventory.
- **One fill per side per step (Bernoulli).** This biases results at coarse time steps (§3). The main comparisons use dt = 0.001.
- **Crude adverse selection.** A fixed jump after every fill.
- **No real-data validation.** The natural next step is to estimate λ(δ) from public limit-order-book data (for example, crypto exchange feeds) and backtest against real trades.

## Reproduce

```bash
git clone https://github.com/luke-ledva/market-making-simulator.git
cd market-making-simulator
make setup      # virtualenv + pinned dependencies
make test       # 22 tests (~2 s)
make results    # all experiments, figures and RESULTS.md (~35 s)
```

## Layout

```
src/mms/
  model.py        Market parameters; Avellaneda-Stoikov, symmetric, GLFT exact and closed-form strategies
  simulate.py     Vectorised Monte Carlo (binomial or Gaussian mid; adverse selection; misspecification)
  metrics.py      P&L statistics, certainty equivalents, bootstrap standard errors
  calibration.py  Maximum-likelihood estimation of the fill-intensity curve
scripts/run_all.py  Every experiment -> results/, reports/
tests/              22 tests
```

**What the tests check:**
- The formulas match the paper, including its reported spreads.
- The exact solution is symmetric at zero inventory, reduces to the base depth at the horizon, respects its inventory bounds, and converges to the closed-form solution far from the horizon.
- Simulated fill rates and zero-volatility P&L match analytic values.
- Inventory accounting is consistent.
- The simulated CARA certainty equivalent of the bounded-inventory exact strategy approaches its analytic value.
- Maximum likelihood recovers the true parameters, with standard errors shrinking like 1/√n.

## References

- Avellaneda, M. & Stoikov, S. (2008). High-frequency trading in a limit order book. *Quantitative Finance* 8(3).
- Guéant, O., Lehalle, C.-A. & Fernandez-Tapia, J. (2013). Dealing with the inventory risk: a solution to the market making problem. *Mathematics and Financial Economics* 7(4).
- Guéant, O. (2016). *The Financial Mathematics of Market Liquidity*. CRC Press.

Code: MIT License.
