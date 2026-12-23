# Hierarchical Risk Parity

Ten stocks that all move together are really one bet. **Hierarchical risk parity (HRP)**, introduced by Marcos López de Prado (2016), groups stocks by how they move, then splits risk between the groups instead of between individual stocks.

This project implements HRP in Python, checks it against [PyPortfolioOpt](https://github.com/robertmartin8/PyPortfolioOpt), and tests whether it actually beats simpler portfolios **out of sample, after trading costs**, using 36 US stocks over 2016–2026.

**Short answer:** HRP lowered volatility by about 12% and clearly beat classic minimum-variance optimisation. But putting the same amount in every stock delivered higher risk-adjusted returns. Simple inverse-volatility weighting matched HRP's risk reduction without needing the clustering.

![Correlation heatmap of 36 stocks, before and after HRP sorting](figures/hrp_heatmap.png)

*Left: the correlations of 36 stocks in alphabetical order. Right: the same correlations in the order HRP's clustering produces. Six blocks appear (consumer staples, utilities, pharma, oil, banks and chips). HRP recovered the sectors from price movements alone, without being told which stock belongs where.*

---

## How HRP works

Starting from a table of daily returns, HRP takes three steps:

1. **Cluster.** Convert each pair's correlation ρ into a distance, `d = √((1 − ρ) / 2)`, then build a tree with single-linkage clustering. Stocks that move together merge first.
2. **Reorder.** Read the tree's leaves from left to right, so similar stocks sit next to each other. This step turns the left heatmap into the right one.
3. **Split.** Starting with all stocks, cut the ordered list in half. Give each half money in inverse proportion to its risk, so the riskier half gets less. Repeat inside each half until every stock has a weight.

The risk of each half is the variance of an inverse-variance portfolio of its stocks. The full implementation is about 25 lines (`hrp_weights` in [`hrp_portfolio.py`](hrp_portfolio.py)). It matches PyPortfolioOpt's `HRPOpt` to within 0.000005 for every stock.

![Dendrogram of the 36 stocks](figures/hrp_dendrogram.png)

Two things stand out in the tree:
- **Oil merges first.** COP, EOG, XOM and CVX all follow the oil price.
- **Eli Lilly (LLY) sits on its own** rather than with the other pharma stocks. Over this period its price followed its weight-loss drugs more than the sector.

## The test

The test is a **monthly walk-forward backtest**, so no strategy ever sees the data it is tested on:

- At the start of each month, each strategy is fitted on the **previous two years** of daily returns only.
- The portfolio is held for the month, and weights drift as prices move.
- At each rebalance, **0.1% of every dollar traded** is deducted as a trading cost.
- The test period is **Dec 2018 – Dec 2026**, about 96 rebalances. It covers the 2020 COVID crash, the 2022 bear market and the April 2025 tariff sell-off.

HRP is compared with three alternatives:

| Strategy | How it splits the money |
|---|---|
| **HRP** | Cluster, reorder, split (above) |
| **Equal weight** | 1/36 in every stock. Simple, and famously hard to beat |
| **Inverse volatility** | More money in calmer stocks, with no clustering. This isolates what the clustering adds |
| **Minimum variance** | Classic Markowitz optimisation (long-only). HRP was designed to fix its instability |

The universe is six stocks from each of six sectors: banks, chips, oil, consumer staples, pharma and utilities.

## Results

![Growth of $1 for each strategy, out of sample](figures/hrp_backtest.png)

| Dec 2018 – Dec 2026 | Annual return | Volatility | Sharpe* | Max drawdown | Traded per rebalance |
|---|---|---|---|---|---|
| **HRP** | 13.7% | 16.3% | 0.84 | **−33.7%** | 7.8% |
| Equal weight | **19.0%** | 18.6% | **1.02** | −37.0% | 2.8% |
| Inverse volatility | 15.5% | 17.1% | 0.91 | −35.7% | 2.5% |
| Minimum variance | 7.9% | **16.2%** | 0.49 | −37.3% | 8.6% |

<sub>*Sharpe ratio with a zero risk-free rate, which is fine for comparing strategies with each other. "Traded per rebalance" is the average share of the portfolio bought (and sold) each month.</sub>

**Return by calendar year** (2018 and 2026 are partial):

| | HRP | Equal weight | Inverse vol | Min variance |
|---|---|---|---|---|
| 2019 | 28.0% | 30.2% | 27.7% | 24.4% |
| 2020 | 6.7% | 7.0% | 5.4% | −5.2% |
| 2021 | 26.7% | 35.8% | 30.5% | 11.7% |
| 2022 | 5.7% | 5.7% | 4.7% | 7.6% |
| 2023 | 1.6% | 12.8% | 6.4% | −8.1% |
| 2024 | 10.9% | 15.6% | 14.0% | 4.2% |
| 2025 | 12.4% | 21.0% | 16.0% | 13.4% |
| 2026 | 19.5% | 25.2% | 21.3% | 19.2% |

## What I found

1. **HRP does reduce risk.** It had 12% lower volatility than equal weight and the shallowest worst drawdown of the four.
2. **The risk reduction was not worth the return given up.** HRP returned 5.3 percentage points a year less than equal weight and had a lower Sharpe ratio. It held little of the volatile chip and bank stocks that led the 2021 and 2023–26 rallies.
3. **The clustering did not add value here.** Inverse-volatility weighting, which skips the clustering, beat HRP on return and Sharpe in every full year from 2021 on, while trading about a third as much.
4. **HRP clearly beat minimum variance** (Sharpe 0.84 vs 0.49). Minimum variance traded the most and had the worst drawdown. This supports the original paper's main claim, that HRP is more robust out of sample than Markowitz optimisation.
5. **Crashes were not where HRP shone.** In 2020 and 2022 it finished level with equal weight. In 2022, equal weight's one-sixth stake in oil, which boomed that year, did as much to cushion the fall as HRP's caution.

## Limitations

- **Survivorship bias.** The 36 stocks are well-known companies that exist today, chosen with hindsight. This flatters strategies that hold more of the volatile winners (NVDA, AVGO, LLY), and equal weight holds the most of them, so the test likely favours equal weight.
- **One universe, one period.** Results could differ with more stocks, other markets or other decades. 2019–2026 was mostly a strong, tech-led bull market.
- **Simple cost model.** A flat 0.1% per dollar traded, with no market impact, taxes or borrowing.
- **Fixed choices.** I did not tune the two-year training window, monthly rebalancing or single-linkage clustering. Other choices may change the ranking.

## Run it yourself

```bash
pip install -r requirements.txt
python hrp_portfolio.py
```

The script downloads prices from Yahoo Finance, checks this HRP implementation against PyPortfolioOpt, saves the charts to `figures/` and the tables to `results/`, and prints the results. Prices update daily, so a rerun will give slightly different numbers from the ones above, which come from a run on 23 December 2026.

## References

- López de Prado, M. (2016). *Building Diversified Portfolios that Outperform Out of Sample.* Journal of Portfolio Management, 42(4), 59–69.
- Martin, R. A. (2021). *PyPortfolioOpt: portfolio optimization in Python.* Journal of Open Source Software, 6(61), 3066.

---

## License

[MIT](LICENSE)

*For learning, not investment advice.*
