# Equity Backtesting & Execution Costs

A Python research notebook exploring how turnover, broker fees, bid–ask spreads, and slippage affect a weekly equity long–short strategy. The project extends a course-provided backtesting workflow with a configurable transaction-cost model, scenario comparisons, and a separate synthetic order-book execution simulator.

**Research question:** How much do backtest results change when trading costs and finite liquidity are made explicit?

[View the notebook](Backtesting_Project_Execution_Costs_v2.ipynb)

## Project focus

The execution-cost extensions are concentrated in **Section 8: Risk Management and Trading Cost**:

- **`TransactionCostModel`** calculates turnover-based costs and separates broker fees, half-spread costs, and slippage.
- **Scenario analysis** compares zero-cost, baseline, and stressed assumptions using the same portfolio construction.
- **`ExecutionModel`** simulates market orders against supplied bid or ask levels, returning filled quantity, remaining quantity, VWAP, and execution status.
- **Performance analysis** compares cumulative wealth, annualized Sharpe ratios, and maximum drawdowns.

The order-book simulator is a standalone component. Its fills do not currently determine the portfolio backtest's returns or costs.

## Notebook workflow

1. **Prepare market data.** Retrieve the current S&P 500 constituent list and daily Yahoo Finance OHLCV data; sample 100 stocks with complete histories and aggregate to Friday-ending weeks.
2. **Construct signals.** Build return, volatility, relative-volume, and moving-average features. Train a PyTorch autoencoder with a return-prediction head, and evaluate a second signal based on the negative rolling correlation of opening prices and volume.
3. **Evaluate portfolios.** Calculate Pearson IC, Spearman rank IC, and quintile returns; explore signal orthogonalization and combination.
4. **Model trading costs.** Form long and short portfolios, estimate turnover from changes in target weights, and compare cost scenarios.

The notebook contains both the upstream research workflow and the execution-cost extensions. The limitations below apply to interpretation of the combined results.

## Data and configuration

| Setting | Current notebook |
| --- | --- |
| Historical price window | January 2015–December 2025 |
| Stock sample | 100 eligible stocks from the current S&P 500 list |
| Sampling and model seed | 42 |
| Observation / rebalance frequency | Weekly |
| Training split | Dates before January 1, 2023 |
| Evaluation split | Dates on or after January 1, 2023 |
| Portfolio buckets | Five signal-ranked quintiles |
| Main cost comparison | Equal-weight long top quintile / short bottom quintile |
| Target exposure | +100% long and −100% short; 200% gross |
| Stop-loss approximation | 5% per position, enabled in the cost comparison |

The current constituent list and complete-history filter introduce survivorship and selection bias. A fixed seed does not freeze the eligible universe or downloaded data.

## Transaction-cost model

For each rebalance, the notebook computes:

```text
turnover = sum(abs(current_target_weight - previous_target_weight))
cost = turnover * (broker_fee_rate + half_spread_rate + slippage_rate)
net_return = gross_return - cost
```

Weights are signed: positive for long positions and negative for short positions. Turnover uses the full sum of absolute changes, without a factor of one-half. Starting from cash, a +100% / −100% portfolio therefore has initial turnover of 2.0.

Rates are decimal fractions of traded notional; 0.0001 equals one basis point (bp).

| Scenario | Broker fee | Half-spread | Slippage | Total per unit turnover |
| --- | ---: | ---: | ---: | ---: |
| Zero cost | 0 bp | 0 bp | 0 bp | 0 bp |
| Baseline | 1 bp | 3 bp | 2 bp | 6 bp |
| Stress | 2 bp | 8 bp | 5 bp | 15 bp |

These are scenario assumptions, not estimates calibrated to a particular broker or security.

After running the class-definition cell:

```python
cost_model = TransactionCostModel(
    broker_fee_rate=0.0001,
    half_spread_rate=0.0003,
    slippage_rate=0.0002,
)

print(f"{cost_model.calculate_cost(1.7):.6f}")  # 0.001020
print(cost_model.cost_breakdown(1.7))
```

At turnover of 1.7, the baseline cost is 0.102%, or 10.2 bp of portfolio value.

## Synthetic execution example

The execution model walks asks from lowest to highest for buys and bids from highest to lowest for sells. Each call treats the supplied dictionary as a standalone book snapshot.

After running the `ExecutionModel` definition:

```python
execution = ExecutionModel()
asks = {100.08: 100, 100.02: 60, 100.05: 50}

filled = execution.execute_buy(150, asks)
print(filled["Filled Shares"])       # 150
print(filled["VWAP"])                # 100.046
print(filled["Execution Status"])    # FILLED

partial = execution.execute_buy(250, asks)
print(partial["Filled Shares"])      # 210
print(partial["Remaining Shares"])   # 40
print(partial["Execution Status"])   # PARTIALLY FILLED
```

This models a single order consuming available depth. It does not model a live exchange, queue priority, latency, book replenishment, or persistent depletion across calls.

## Running the notebook

The repository currently contains one notebook:

[`Backtesting_Project_Execution_Costs_v2.ipynb`](Backtesting_Project_Execution_Costs_v2.ipynb)

The notebook metadata records Python 3.11.7. Dependencies are not yet locked. The suggested setup below uses pandas 2.x to retain the grouping-column behavior used by the notebook.

Clone the repository:

```bash
git clone https://github.com/Hibiki-Ganaha/Backtesting_Project_Execution_Costs.git
cd Backtesting_Project_Execution_Costs
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on macOS/Linux, or `.venv\Scripts\Activate.ps1` in Windows PowerShell. Then install dependencies and open JupyterLab:

```bash
python -m pip install numpy "pandas>=2.2,<3" matplotlib yfinance requests lxml scikit-learn scipy torch statsmodels jupyterlab
python -m jupyterlab
```

Open the notebook, restart the kernel, and run cells from top to bottom. Later sections redefine some helper functions, so rerunning earlier sections in an existing kernel can produce inconsistent behavior.

Internet access is required to retrieve constituents and price data. The model uses CUDA when available and otherwise runs on CPU. Downloads, package versions, and hardware can affect reproducibility; this installation command is not a validated dependency lockfile.

## Outputs and interpretation

The saved cost comparison contains 156 weekly observations, dated January 6, 2023 through December 26, 2025. It produces:

- Weekly gross and net long–short returns.
- Turnover and costs separated by component.
- Cumulative wealth curves under all three scenarios.
- Cumulative return, annualized Sharpe ratio, and maximum drawdown.

Sharpe ratios use weekly mean return divided by weekly standard deviation, multiplied by the square root of 52; no risk-free rate is subtracted.

**The saved combined-signal results are exploratory and contain look-ahead bias.** In Section 7, `calc_icorr` uses `ret_1w_fwd` to calculate date-specific ICs. Those ICs determine signal-combination weights that are merged back onto the same dates. Future returns therefore influence the portfolios being evaluated.

The cost comparisons illustrate sensitivity under the implemented assumptions. The saved absolute returns and Sharpe ratios should not be treated as validated out-of-sample performance.

## Methodological limitations and next steps

- **Signal timing:** Replace same-date forward-return-based combination weights with weights estimated from outcomes already observable at the rebalance. Audit training labels at the split boundary and the assumption of execution at the same close used to construct features.
- **Historical universe:** Use point-in-time constituents and retain delisted securities where data permits.
- **Turnover:** Current costs use changes between target portfolios. They do not account for weight drift, additional trades caused by stop exits, or final liquidation.
- **Stop execution:** Weekly highs/lows trigger an assumed exact 5% stop fill. This omits gaps and intraperiod execution details, and combines raw OHLC stop checks with adjusted-close returns.
- **Cost coverage:** Stock-borrow fees, financing costs, and size-dependent market impact are not modeled.
- **Reproducibility:** Cache a dated data snapshot, pin dependencies, separate notebook helpers into modules, and add checks for signal timing and portfolio accounting.

## Attribution

Developed by **Alexander Seo** as an extension of course-provided equity research and backtesting material. The project-specific additions focus on the transaction-cost class, its integration into portfolio accounting, the three-scenario cost comparison, and the separate execution simulator. The earlier data, signal-generation, and portfolio-analysis workflow provides the research foundation.
