# Trader Performance vs Market Sentiment
## Hyperliquid DEX x Bitcoin Fear/Greed Index

**Primetrade.ai | Data Science Intern Assignment**

**GitHub:** https://github.com/MMH5429/primetrade-trader-sentiment-analysis

---

## Overview

This project analyses how Bitcoin market sentiment (Fear/Greed Index) relates to
trader behaviour and profitability on the Hyperliquid DEX. The core finding is
**counterintuitive and actionable**: Hyperliquid traders are significantly MORE
profitable on Fear days — revealing a sophisticated counter-cyclical strategy that
can be formalised into trading rules.

---

## Quick Start

### 1. Install dependencies

```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn jupyter
```

### 2. Place data files

Ensure the following files are in the project root:
- `fear_greed.csv` — Bitcoin Fear/Greed Index
- `hyperliquid_trades.csv` — Hyperliquid trader history

### 3. Run the analysis (generates all charts + output CSVs)

```bash
python analysis.py
```

### 4. Open the notebook in Jupyter

```bash
jupyter notebook trader_analysis.ipynb
```

Run all cells top to bottom. All charts are re-generated inline.

---

## Project Structure

```
.
├── trader_analysis.ipynb     # Main notebook (all Parts A, B, C + Bonus)
├── analysis.py               # Standalone script (generates charts + output)
├── fear_greed.csv            # Dataset 1: Bitcoin Fear/Greed Index
├── hyperliquid_trades.csv    # Dataset 2: Hyperliquid trader history
├── charts/
│   ├── fig1_performance_by_sentiment.png
│   ├── fig2_behaviour_by_sentiment.png
│   ├── fig3_longbias_volume_timeseries.png
│   ├── fig4_segmentation.png
│   ├── fig5_segment_sentiment.png
│   ├── fig6_strategy_illustration.png
│   ├── fig7_feature_importance.png
│   ├── fig8_correlation_heatmap.png
│   ├── fig9_fg_vs_metrics_scatter.png
│   └── fig10_monthly_pnl_heatmap.png
└── output/
    ├── daily_pnl_with_sentiment.csv
    ├── account_summary.csv
    └── model_feature_importance.csv
```

---

## Datasets

| Dataset | Rows | Date Range | Key Fields |
|---------|------|-----------|-----------|
| Fear/Greed Index | 2,644 | 2018-02-01 to 2025-05-02 | date, value, classification |
| Hyperliquid Trades | 211,224 | 2023-05-01 to 2025-05-01 | Account, Direction, Size USD, Closed PnL |

- **32 unique accounts**, **246 coins**, **full overlap** of both datasets: May 2023 – May 2025
- Zero missing values in either dataset
- Fear/Greed collapsed to 3 levels: **Fear** (Fear + Extreme Fear), **Greed** (Greed + Extreme Greed), **Neutral**

---

## Methodology

### Data Preparation (Part A)
- Timestamps parsed from `DD-MM-YYYY HH:MM` (IST) and aligned to daily granularity
- Closing trades isolated using `Direction` column (`Close Long`, `Close Short`, etc.)
- Key metrics computed per account per day: daily PnL, win rate, position size, long bias, trade frequency

### Analysis (Part B)
- **Statistical tests:** Mann-Whitney U (non-parametric, appropriate for skewed PnL distributions)
- **Significance threshold:** p < 0.05 (*), p < 0.01 (**), p < 0.001 (***)
- **Three segmentation axes:**
  1. Position size (large vs small, median split)
  2. Trade frequency (frequent vs infrequent, median split)
  3. Win rate profile (Losing Bias < 45%, Balanced 45-65%, Consistent Winner > 65%)

### Predictive Model (Bonus)
- **Target:** Next-day profitability (binary: profitable or not)
- **Features:** Prior-day behaviour + rolling 3-day metrics + sentiment encoding
- **Models:** Logistic Regression, Gradient Boosting (5-fold CV)
- **Result:** ROC-AUC ~0.64, meaningful signal above chance (0.5)

---

## Key Findings

| Finding | Metric | Fear | Greed | p-value |
|---------|--------|------|-------|---------|
| PnL is higher on Fear days | Median daily PnL | $825 | $541 | 0.011 * |
| Win rate is higher on Fear | Win rate | 87% | 84% | <0.001 *** |
| Position sizes are larger on Fear | Avg position size | $8,530 | $5,955 | — |
| Long bias is higher on Fear | Long bias ratio | 0.57 | 0.47 | — |
| Profit factor higher on Greed | Profit factor | 1.75x | 4.53x | 0.006 ** |

**Interpretation:** Hyperliquid traders systematically "buy the fear" — they increase
position sizes, go more long, trade more frequently on Fear days, and are *rewarded* with
better win rates and higher daily PnL. On Greed days, individual winning trades are much
larger (higher profit factor) but occur less often.

---

## Strategy Recommendations (Part C)

### Strategy 1 — "Lean Long and Upsize During Fear Days"
> When Fear/Greed Index < 40, increase position sizes by 30-40% and tilt long.
> On Extreme Fear (index < 25), go to maximum long allocation.

- **Evidence:** Fear-day median PnL is 52% higher; traders who upsize on Fear outperform
- **Target:** Balanced and Losing-Bias traders who currently don't exploit Fear opportunities
- **Risk control:** Hard stop-loss at 2x normal size to limit tail-risk

### Strategy 2 — "Quality Over Quantity on Greed Days"
> When Fear/Greed Index > 60, reduce trade count by 25-30% and hold winning positions longer.

- **Evidence:** Profit factor is 2.6x higher on Greed days — the big wins are there, but rare;
  over-trading on Greed days dilutes returns for Balanced traders
- **Target:** Frequent traders and Balanced traders
- **Action:** Set a daily trade count cap; let winners run; tighten entry criteria

---

## Bonus Model Performance

| Model | ROC-AUC | Accuracy |
|-------|---------|---------|
| Logistic Regression | 0.639 | 87.8% |
| Gradient Boosting | 0.625 | 86.4% |

Top features: prior-day win rate, rolling PnL trend (3d MA), sentiment encoding,
fear/greed index value. Sentiment alone adds measurable lift to the base rate.

---

## Contact

Submitted for Primetrade.ai Junior Data Scientist – Trader Behavior Insights
