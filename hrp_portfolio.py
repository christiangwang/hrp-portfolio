"""
Hierarchical risk parity (HRP), built from scratch and tested out of sample.

Downloads 10 years of daily prices for 36 US stocks, checks a from-scratch HRP
against PyPortfolioOpt, draws the clustering charts, then runs a monthly
walk-forward backtest of HRP against three simpler strategies, after trading costs.

Run:  pip install -r requirements.txt  then  python hrp_portfolio.py
"""
import yfinance as yf
from pypfopt import HRPOpt

# 36 stocks, 6 from each of 6 sectors, so there are real groups for HRP to find
sectors = {
    "Banks":     ["JPM", "BAC", "WFC", "C", "GS", "MS"],
    "Chips":     ["NVDA", "AMD", "INTC", "QCOM", "AVGO", "TXN"],
    "Oil":       ["XOM", "CVX", "COP", "EOG", "SLB", "OXY"],
    "Staples":   ["KO", "PEP", "PG", "CL", "KMB", "MDLZ"],
    "Pharma":    ["JNJ", "PFE", "MRK", "ABBV", "LLY", "BMY"],
    "Utilities": ["NEE", "DUK", "SO", "D", "AEP", "XEL"],
}
tickers = [t for group in sectors.values() for t in group]
YEARS = 10
prices = yf.download(tickers, period=f"{YEARS}y")["Close"]
returns = prices.pct_change(fill_method=None).dropna()

hrp = HRPOpt(returns)
hrp.optimize()
print(hrp.clean_weights())

# sum these to make sure they sum to 1
sum_weights = sum(hrp.clean_weights().values())
print(sum_weights) # they do!

# the HRP (hierarchical risk parity)

import numpy as np, pandas as pd
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform

# how risky is a group of stocks? (inverse-variance weights inside the group, then portfolio variance)
def cluster_var(cov, names):
    c = cov.loc[names, names]
    w = 1 / np.diag(c); w /= w.sum()
    return w @ c.values @ w

# steps 1 and 2, kept separate so the charts can reuse them
def build_tree(corr):
    # 1. cluster: turn correlation into distance, then build the family tree
    dist = np.sqrt(np.clip((1 - corr) / 2, 0, 1))
    link = linkage(squareform(dist, checks=False), method="single")
    # 2. reorder: read the tree's leaves so similar stocks sit next to each other
    order = list(corr.index[leaves_list(link)])
    return link, order

def hrp_weights(returns):
    cov, corr = returns.cov(), returns.corr()
    link, order = build_tree(corr)

    # 3. split: cut every group in half, give the safer half more money, repeat
    w = pd.Series(1.0, index=order)
    clusters = [order]
    while clusters:
        clusters = [c[i:j] for c in clusters if len(c) > 1
                    for i, j in ((0, len(c) // 2), (len(c) // 2, len(c)))]
        for a, b in zip(clusters[::2], clusters[1::2]):
            va, vb = cluster_var(cov, a), cluster_var(cov, b)
            w[a] *= 1 - va / (va + vb)
            w[b] *= va / (va + vb)
    return w.sort_index()

# check my version against the library: the two columns should match
mine = hrp_weights(returns)
lib = pd.Series(hrp.clean_weights())
print(pd.DataFrame({"mine": mine, "library": lib}).round(4))
print("max difference:", (mine - lib).abs().max())


# ---------------------------------------------------------------
# step 5: charts
# ---------------------------------------------------------------
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram

corr = returns.corr()
link, order = build_tree(corr)

# before vs after: the same correlations, unsorted (alphabetical) vs in HRP's order
before = corr.sort_index().sort_index(axis=1)
after = corr.loc[order, order]

fig, axes = plt.subplots(1, 2, figsize=(18, 8))
for ax, table, title in [(axes[0], before, "Before: alphabetical order"),
                         (axes[1], after, "After: sorted by HRP's clusters")]:
    sns.heatmap(table, ax=ax, cmap="RdBu_r", vmin=-1, vmax=1, square=True,
                xticklabels=True, yticklabels=True, cbar_kws={"shrink": 0.7, "label": "correlation"})
    ax.set_title(title, fontsize=14)
    ax.tick_params(labelsize=7)
fig.suptitle(f"How 36 stocks move together (daily returns, last {YEARS} years)", fontsize=16)
fig.tight_layout()
fig.savefig("figures/hrp_heatmap.png", dpi=200)

# the family tree itself: which stocks merge first
fig, ax = plt.subplots(figsize=(14, 5))
dendrogram(link, labels=list(corr.index), ax=ax, leaf_font_size=8, color_threshold=0)
ax.set_title("HRP's family tree: stocks that move together merge first")
ax.set_ylabel("distance (0 = identical moves)")
fig.tight_layout()
fig.savefig("figures/hrp_dendrogram.png", dpi=200)

# where the money goes: HRP weights vs putting the same amount in every stock
fig, ax = plt.subplots(figsize=(14, 5))
pd.DataFrame({"HRP": mine[order], "Equal weight": 1 / len(order)}, index=order).plot.bar(ax=ax, width=0.8)
ax.set_title("Where the money goes")
ax.set_ylabel("share of portfolio")
fig.tight_layout()
fig.savefig("figures/hrp_weights.png", dpi=200)

print("saved figures/hrp_heatmap.png, hrp_dendrogram.png and hrp_weights.png")


# ---------------------------------------------------------------
# step 6: walk-forward backtest
# every month: fit each strategy on the past 2 years only, hold it for the next month,
# pay trading costs on whatever has to change, then step forward and repeat.
# the model never sees the month it's being tested on.
# (caveat for the write-up: these are companies that exist today, so there's some survivorship bias)
# ---------------------------------------------------------------
from pypfopt import EfficientFrontier

TRAIN_DAYS = 504      # about 2 years of trading days
COST = 0.001          # 0.1% of every dollar traded

def equal_weights(train):
    return pd.Series(1 / train.shape[1], index=train.columns)

def inverse_vol_weights(train):
    w = 1 / train.std()
    return w / w.sum()

def min_variance_weights(train):
    ef = EfficientFrontier(None, train.cov() * 252, weight_bounds=(0, 1))
    return pd.Series(ef.min_volatility())

strategies = {
    "HRP": hrp_weights,
    "Equal weight": equal_weights,
    "Inverse volatility": inverse_vol_weights,
    "Minimum variance": min_variance_weights,
}

def backtest(returns, weight_fn):
    dates = returns.index
    # first trading day of each month, once there are 2 years of history behind it
    starts = [i for i in range(TRAIN_DAYS, len(dates))
              if i == TRAIN_DAYS or dates[i].month != dates[i - 1].month]
    daily, traded = [], []
    held = None
    for k, start in enumerate(starts):
        end = starts[k + 1] if k + 1 < len(starts) else len(dates)
        target = weight_fn(returns.iloc[start - TRAIN_DAYS:start]).reindex(returns.columns).fillna(0)
        trade = 0.0 if held is None else (target - held).abs().sum()   # first month: buying in, not counted
        traded.append(trade)
        w = target.copy()
        for day in range(start, end):
            r = returns.iloc[day]
            gross = (w * r).sum()
            net = gross - (trade * COST if day == start else 0)          # pay costs on rebalance day
            daily.append((dates[day], net))
            w = w * (1 + r) / (1 + gross)                                # weights drift as prices move
        held = w
    return pd.Series(dict(daily)), np.mean(traded[1:])

def summarise(r, turnover):
    growth = (1 + r).cumprod()
    years = len(r) / 252
    annual = growth.iloc[-1] ** (1 / years) - 1
    vol = r.std() * np.sqrt(252)
    return {
        "Annual return": annual,
        "Volatility": vol,
        "Sharpe": annual / vol,
        "Max drawdown": (growth / growth.cummax() - 1).min(),
        "Traded per rebalance": turnover / 2,   # one-way: share of the portfolio bought (= sold)
    }

results, curves, dailies = {}, {}, {}
for name, fn in strategies.items():
    r, turnover = backtest(returns, fn)
    curves[name] = (1 + r).cumprod()
    dailies[name] = r
    results[name] = summarise(r, turnover)

table = pd.DataFrame(results).T
print(f"\nout-of-sample results, {curves['HRP'].index[0]:%b %Y} to {curves['HRP'].index[-1]:%b %Y}, after {COST:.1%} costs")
print(table.to_string(formatters={
    "Annual return": "{:.1%}".format, "Volatility": "{:.1%}".format, "Sharpe": "{:.2f}".format,
    "Max drawdown": "{:.1%}".format, "Traded per rebalance": "{:.1%}".format}))
table.to_csv("results/hrp_backtest_results.csv")

# year by year: which strategy won when?
yearly = pd.DataFrame({name: (1 + r).groupby(r.index.year).prod() - 1 for name, r in dailies.items()})
print("\nreturn by calendar year (first and last years are partial)")
print(yearly.to_string(float_format="{:.1%}".format))
yearly.to_csv("results/hrp_backtest_by_year.csv")

fig, ax = plt.subplots(figsize=(12, 6))
for name, curve in curves.items():
    ax.plot(curve.index, curve, label=name, linewidth=2.2 if name == "HRP" else 1.4)
ax.axhline(1, color="grey", linewidth=0.8, linestyle="--")
ax.set_title("Growth of $1, out of sample (rebalanced monthly, after trading costs)")
ax.set_ylabel("value of $1")
ax.legend()
fig.tight_layout()
fig.savefig("figures/hrp_backtest.png", dpi=200)
print("saved figures/hrp_backtest.png and results/")

plt.show()
