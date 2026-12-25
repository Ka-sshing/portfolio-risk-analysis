# Portfolio Risk Analysis

**Value at Risk, Stress Testing and Portfolio Optimization**

Personal quantitative finance project by **Eason Wong**, undergraduate student in Mathematics and Computer Science (MIASHS) at Université Paris 1 Panthéon-Sorbonne.

## Overview

I wanted to understand how different investment portfolios behave during market crises and compare the information provided by Value at Risk and stress testing. I built four hypothetical portfolios with different risk profiles and analysed them using daily adjusted closing prices from Yahoo Finance.

The project also explores alternative asset allocations using Markowitz's mean-variance framework.

[Open the analysis notebook](portfolio_risk_analysis.ipynb)

## Portfolio universe

| Portfolio | Allocation | Objective |
| --- | --- | --- |
| Diversified | 50% equities and listed real estate, 30% bonds, 20% commodities | Diversify across sectors, regions and asset classes |
| Concentrated | Toyota, Ford, Volkswagen and Honda (25% each) | Study sector concentration |
| Aggressive | Nasdaq-100 (40%), semiconductors (20%), consumer discretionary (20%), biotech (20%) | Study growth-oriented equity risk |
| Defensive | 60% bonds, 30% defensive equities, 10% gold | Limit drawdowns during market shocks |

## Methodology

1. **Portfolio construction:** daily returns, covariance and correlation matrices, annualized return and volatility, Sharpe ratio.
2. **Value at Risk:** one-day 99% VaR using empirical quantiles, a Gaussian parametric model and Monte Carlo simulation. The Cholesky decomposition is implemented manually to simulate correlated asset returns.
3. **Stress testing:** maximum drawdowns and correlation heatmaps during historical crises; 50 independent one-year paths in the hypothetical stress scenario.
4. **Allocation optimization:** 50,000 randomly generated long-only allocations per portfolio, compared using their in-sample Sharpe ratios.

### Stress scenarios

| Scenario | Period |
| --- | --- |
| Global financial crisis | October 2007 – March 2009 |
| COVID-19 market shock | February – April 2020 |
| Inflation and monetary tightening | Full year 2022 |
| Hypothetical commodity supply shock | 252 simulated trading days, asset-level shocks and a 30% volatility increase |

## Results

The executed notebook contains 27 charts and numerical output. The common sample covers 3 January 2008 to 31 December 2025 (4,516 daily returns).

### Portfolio performance

![Historical portfolio wealth](portfolio_wealth.png)

### Value at Risk

![Comparison of one-day 99% Value at Risk estimates](var_comparison.png)

### Historical stress tests

![Portfolio drawdowns during historical stress periods](stress_drawdowns.png)

The 2007–2009 stress scenario is unavailable for portfolios containing IBCX.DE because its price history begins in January 2008.

## Data and assumptions

- Requested data range: January 2007 to December 2025, subject to ticker availability.
- Adjusted closing prices via `yfinance`; EUR-denominated IBCX.DE prices converted to USD using EUR/USD.
- Main risk and return comparisons use the same complete daily observations across all four portfolios.
- No backward filling before an asset's first observation. Incomplete historical stress windows are reported as unavailable.
- Daily rebalancing, no transaction costs, no leverage, 252 trading days per year and a 2% annual risk-free rate.
- Fixed random seeds for reproducibility given the same input data and package versions.

## Run the project

Python 3.12 is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate  # macOS / Linux
python -m pip install -r requirements.txt
jupyter lab
```

Open `portfolio_risk_analysis.ipynb` and select **Run All Cells**. An internet connection and working Yahoo Finance access are required. The notebook generates the numerical comparison tables and charts directly. Historical market data is not included in the repository.

To run the offline numerical checks without downloading prices:

```bash
python -m unittest discover -s tests -v
```

## Limitations and next steps

The Gaussian simulations use constant covariance and do not capture all forms of tail risk. Historical replay is retrospective, and the allocation search is in-sample rather than a proof of future performance. ETF proxies, currency conversion and asynchronous market closes are also imperfect.

Next, I would like to explore Expected Shortfall, rolling VaR backtesting, and out-of-sample portfolio optimization.

## Tools

Python · NumPy · pandas · SciPy · Matplotlib · seaborn · yfinance · Jupyter

This is an educational research project, not investment advice.
