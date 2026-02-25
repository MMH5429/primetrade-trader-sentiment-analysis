"""
Primetrade.ai Intern Assignment
Trader Performance vs Market Sentiment (Hyperliquid × Fear/Greed Index)
"""

import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')   # non-interactive backend for script execution
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report
import os

# ── Style ──────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'figure.dpi': 130,
    'figure.facecolor': 'white',
    'axes.facecolor': '#f8f9fa',
    'axes.grid': True,
    'grid.alpha': 0.4,
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.titleweight': 'bold',
    'axes.labelsize': 11,
})
FEAR_COLOR    = '#c0392b'
GREED_COLOR   = '#27ae60'
NEUTRAL_COLOR = '#7f8c8d'

os.makedirs('charts', exist_ok=True)
os.makedirs('output', exist_ok=True)

# =============================================================================
# PART A — DATA PREPARATION
# =============================================================================
print("=" * 65)
print("PART A — DATA PREPARATION")
print("=" * 65)

# ── A1. Load raw files ────────────────────────────────────────────────────────
df_fg     = pd.read_csv('fear_greed.csv')
df_trades = pd.read_csv('hyperliquid_trades.csv')

print(f"\nFear/Greed  : {df_fg.shape[0]:,} rows x {df_fg.shape[1]} cols")
print(f"  Missing   : {df_fg.isnull().sum().to_dict()}")
print(f"  Duplicates: {df_fg.duplicated().sum()}")
print(f"Hyperliquid : {df_trades.shape[0]:,} rows x {df_trades.shape[1]} cols")
print(f"  Missing   : {df_trades.isnull().sum().to_dict()}")
print(f"  Duplicates: {df_trades.duplicated().sum()}")
print(f"  Accounts  : {df_trades['Account'].nunique()}")
print(f"  Coins     : {df_trades['Coin'].nunique()}")

# ── A2. Cleaning & type conversion ───────────────────────────────────────────
df_fg['date']  = pd.to_datetime(df_fg['date'])
df_fg['value'] = pd.to_numeric(df_fg['value'], errors='coerce')

def to_3class(cls):
    if 'Greed' in str(cls): return 'Greed'
    if 'Fear'  in str(cls): return 'Fear'
    return 'Neutral'

df_fg['sentiment'] = df_fg['classification'].apply(to_3class)

print("\nSentiment distribution:")
print(df_fg['sentiment'].value_counts().rename('count').to_frame().to_string())

# Hyperliquid timestamps
df_trades['datetime']   = pd.to_datetime(df_trades['Timestamp IST'], format='%d-%m-%Y %H:%M', errors='coerce')
df_trades['trade_date'] = df_trades['datetime'].dt.normalize()

NUM_COLS = ['Execution Price', 'Size Tokens', 'Size USD', 'Start Position', 'Closed PnL', 'Fee']
for col in NUM_COLS:
    df_trades[col] = pd.to_numeric(df_trades[col], errors='coerce').fillna(0.0)

print(f"\nTimestamp parse errors: {df_trades['datetime'].isna().sum()}")
print(f"Trade date range: {df_trades['trade_date'].min().date()} to {df_trades['trade_date'].max().date()}")

print("\nDirection breakdown:")
print(df_trades['Direction'].value_counts().to_string())

# ── A3. Align by date (find overlap) ─────────────────────────────────────────
trade_min = df_trades['trade_date'].min()
trade_max = df_trades['trade_date'].max()
overlap_start = max(trade_min, df_fg['date'].min())
overlap_end   = min(trade_max, df_fg['date'].max())

print(f"\nOverlap window: {overlap_start.date()} to {overlap_end.date()}")

df_trades_ov = df_trades[
    (df_trades['trade_date'] >= overlap_start) &
    (df_trades['trade_date'] <= overlap_end)
].copy()
print(f"Trades in overlap: {len(df_trades_ov):,} / {len(df_trades):,}")

# ── A4. Create key metrics ────────────────────────────────────────────────────
CLOSING_DIRS = {'Close Long', 'Close Short', 'Short > Long', 'Long > Short',
                'Auto-Deleveraging', 'Liquidated Isolated Short', 'Settlement'}

df_trades_ov['is_closing']    = df_trades_ov['Direction'].isin(CLOSING_DIRS)
df_trades_ov['is_long_open']  = df_trades_ov['Direction'] == 'Open Long'
df_trades_ov['is_short_open'] = df_trades_ov['Direction'] == 'Open Short'

df_close = df_trades_ov[df_trades_ov['is_closing']].copy()
print(f"\nClosing trades : {len(df_close):,}")
print(f"  Profit       : {(df_close['Closed PnL'] > 0).sum():,}")
print(f"  Loss         : {(df_close['Closed PnL'] < 0).sum():,}")

# Daily PnL per account
daily_pnl = (
    df_close.groupby(['Account', 'trade_date'])
    .agg(
        daily_pnl       = ('Closed PnL', 'sum'),
        n_closing       = ('Closed PnL', 'count'),
        wins            = ('Closed PnL', lambda x: (x > 0).sum()),
        losses          = ('Closed PnL', lambda x: (x < 0).sum()),
        gross_profit    = ('Closed PnL', lambda x: x[x > 0].sum()),
        gross_loss_abs  = ('Closed PnL', lambda x: (-x[x < 0]).sum()),
        avg_trade_pnl   = ('Closed PnL', 'mean'),
        max_loss        = ('Closed PnL', 'min'),
    )
    .reset_index()
)
daily_pnl['win_rate']       = daily_pnl['wins'] / daily_pnl['n_closing']
daily_pnl['profit_factor']  = daily_pnl['gross_profit'] / daily_pnl['gross_loss_abs'].replace(0, np.nan)
daily_pnl['max_loss_abs']   = daily_pnl['max_loss'].abs()

# Daily behaviour per account
daily_beh = (
    df_trades_ov.groupby(['Account', 'trade_date'])
    .agg(
        n_trades      = ('Trade ID', 'count'),
        avg_size_usd  = ('Size USD', 'mean'),
        total_vol     = ('Size USD', 'sum'),
        n_open_long   = ('is_long_open',  'sum'),
        n_open_short  = ('is_short_open', 'sum'),
        pct_crossed   = ('Crossed', 'mean'),
        total_fees    = ('Fee', 'sum'),
    )
    .reset_index()
)
daily_beh['long_bias'] = (
    daily_beh['n_open_long'] /
    (daily_beh['n_open_long'] + daily_beh['n_open_short']).replace(0, np.nan)
)

# Merge sentiment
fg_lookup = df_fg.set_index('date')[['sentiment', 'value']].rename(columns={'value': 'fg_value'})
daily_pnl = daily_pnl.join(fg_lookup, on='trade_date')
daily_beh = daily_beh.join(fg_lookup, on='trade_date')

combined = daily_pnl.merge(daily_beh, on=['Account', 'trade_date'], suffixes=('', '_beh'))
if 'sentiment_beh' in combined.columns:
    combined['sentiment'] = combined['sentiment'].fillna(combined['sentiment_beh'])
    combined.drop(columns=[c for c in combined if c.endswith('_beh')], inplace=True, errors='ignore')

# Account-level summary for segmentation
acct_summary = (
    df_close.groupby('Account')
    .agg(
        total_pnl     = ('Closed PnL', 'sum'),
        n_trades      = ('Closed PnL', 'count'),
        win_rate      = ('Closed PnL', lambda x: (x > 0).mean()),
        avg_trade_pnl = ('Closed PnL', 'mean'),
        pnl_std       = ('Closed PnL', 'std'),
        avg_size_usd  = ('Size USD', 'mean'),
    )
    .reset_index()
)
acct_daily = df_trades_ov.groupby('Account')['trade_date'].nunique().rename('active_days')
acct_summary = acct_summary.join(acct_daily, on='Account')
acct_summary['trades_per_day'] = acct_summary['n_trades'] / acct_summary['active_days']

print("\nPart A summary:")
print(f"  Account-days with PnL data : {len(daily_pnl):,}")
print(f"  Sentiment coverage:")
print(daily_pnl['sentiment'].value_counts().rename('account-days').to_frame().to_string())

# =============================================================================
# PART B — ANALYSIS
# =============================================================================
print("\n" + "=" * 65)
print("PART B — ANALYSIS")
print("=" * 65)

fg_pnl = daily_pnl[daily_pnl['sentiment'].isin(['Fear', 'Greed'])].copy()
fg_beh = daily_beh[daily_beh['sentiment'].isin(['Fear', 'Greed'])].copy()

# ── B1. Statistical tests ─────────────────────────────────────────────────────
print("\nMann-Whitney U: Fear vs Greed performance metrics")
print(f"{'Metric':<28} {'Fear median':>14} {'Greed median':>14} {'p-value':>10} {'sig':>5}")
print("-" * 75)
for metric, col in [
    ("Daily PnL (USD)",     'daily_pnl'),
    ("Win Rate",            'win_rate'),
    ("Max Loss (abs)",      'max_loss_abs'),
    ("Profit Factor",       'profit_factor'),
    ("Avg Trade PnL",       'avg_trade_pnl'),
]:
    f = fg_pnl[fg_pnl['sentiment'] == 'Fear'][col].dropna()
    g = fg_pnl[fg_pnl['sentiment'] == 'Greed'][col].dropna()
    stat, p = stats.mannwhitneyu(f, g, alternative='two-sided')
    sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
    print(f"  {metric:<26} {f.median():>14.3f} {g.median():>14.3f} {p:>10.4f} {sig:>5}")

# ── Figure 1: Performance comparison ─────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
fig.suptitle('Fig 1 — Trader Performance: Fear Days vs Greed Days',
             fontsize=14, fontweight='bold', y=1.01)

metrics = [
    ('daily_pnl',      'Daily PnL (USD)',         True,  (-3000, 3000)),
    ('win_rate',       'Win Rate',                 False, (0, 1)),
    ('max_loss_abs',   'Worst Trade Loss (USD)',   True,  (0, 10000)),
    ('n_closing',      'Closing Trades / Day',     False, None),
    ('profit_factor',  'Profit Factor',            True,  (0, 5)),
    ('avg_trade_pnl',  'Avg Trade PnL (USD)',      True,  (-500, 500)),
]

for ax, (col, label, do_clip, ylim) in zip(axes.flat, metrics):
    data_f = fg_pnl[fg_pnl['sentiment'] == 'Fear'][col].dropna()
    data_g = fg_pnl[fg_pnl['sentiment'] == 'Greed'][col].dropna()
    if do_clip and ylim:
        data_f = data_f.clip(*ylim)
        data_g = data_g.clip(*ylim)

    bp = ax.boxplot(
        [data_f, data_g],
        labels=['Fear', 'Greed'],
        patch_artist=True,
        medianprops=dict(color='black', linewidth=2),
        flierprops=dict(marker='o', markersize=2, alpha=0.3),
        widths=0.5,
    )
    bp['boxes'][0].set_facecolor(FEAR_COLOR + '99')
    bp['boxes'][1].set_facecolor(GREED_COLOR + '99')
    for i, (d, c) in enumerate([(data_f, FEAR_COLOR), (data_g, GREED_COLOR)], 1):
        ax.scatter(i, d.mean(), color=c, zorder=5, s=60, marker='D')

    stat, p = stats.mannwhitneyu(data_f, data_g, alternative='two-sided')
    sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
    ax.set_title(f'{label}  (p={p:.3f} {sig})')
    ax.set_ylabel(label)
    if ylim:
        ax.set_ylim(ylim)

plt.tight_layout()
plt.savefig('charts/fig1_performance_by_sentiment.png', dpi=150, bbox_inches='tight')
plt.close()
print("\nSaved: charts/fig1_performance_by_sentiment.png")

# ── Figure 2: Behaviour comparison ───────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
fig.suptitle('Fig 2 — Trader Behaviour: Fear Days vs Greed Days',
             fontsize=14, fontweight='bold', y=1.01)

beh_metrics = [
    ('n_trades',     'Total Trades / Day',       None),
    ('avg_size_usd', 'Avg Position Size (USD)',   (0, 50000)),
    ('total_vol',    'Daily Volume (USD)',         (0, 500000)),
    ('long_bias',    'Long Bias (0=Short, 1=Long)',(0, 1)),
    ('pct_crossed',  'Cross-Margin Ratio',         (0, 1)),
    ('total_fees',   'Total Fees / Day (USD)',     (0, 500)),
]

for ax, (col, label, ylim) in zip(axes.flat, beh_metrics):
    data_f = fg_beh[fg_beh['sentiment'] == 'Fear'][col].dropna()
    data_g = fg_beh[fg_beh['sentiment'] == 'Greed'][col].dropna()
    if ylim:
        data_f = data_f.clip(*ylim)
        data_g = data_g.clip(*ylim)

    bp = ax.boxplot(
        [data_f, data_g],
        labels=['Fear', 'Greed'],
        patch_artist=True,
        medianprops=dict(color='black', linewidth=2),
        flierprops=dict(marker='o', markersize=2, alpha=0.3),
        widths=0.5,
    )
    bp['boxes'][0].set_facecolor(FEAR_COLOR + '99')
    bp['boxes'][1].set_facecolor(GREED_COLOR + '99')
    for i, (d, c) in enumerate([(data_f, FEAR_COLOR), (data_g, GREED_COLOR)], 1):
        ax.scatter(i, d.mean(), color=c, zorder=5, s=60, marker='D')

    stat, p = stats.mannwhitneyu(data_f, data_g, alternative='two-sided')
    sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
    ax.set_title(f'{label}  (p={p:.3f} {sig})')
    ax.set_ylabel(label)
    if ylim:
        ax.set_ylim(ylim)

plt.tight_layout()
plt.savefig('charts/fig2_behaviour_by_sentiment.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: charts/fig2_behaviour_by_sentiment.png")

# ── Figure 3: Time-series — Long bias and Volume vs Fear/Greed ───────────────
fg_ts = df_fg[(df_fg['date'] >= overlap_start) & (df_fg['date'] <= overlap_end)].copy()

daily_lb = (
    df_trades_ov.groupby('trade_date')
    .apply(lambda x: x['is_long_open'].sum() / max(x['is_long_open'].sum() + x['is_short_open'].sum(), 1))
    .rename('long_bias')
    .reset_index()
)
daily_vol = df_trades_ov.groupby('trade_date')['Size USD'].sum().rename('volume').reset_index()

fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
fig.suptitle('Fig 3 — Long Bias & Trading Volume vs Fear/Greed Index',
             fontsize=13, fontweight='bold')

ax1 = axes[0]
ax1t = ax1.twinx()
ax1t.fill_between(fg_ts['date'], fg_ts['value'], alpha=0.15, color='orange', label='Fear/Greed Value')
ax1t.set_ylabel('Fear/Greed Index', color='orange')
ax1t.tick_params(axis='y', labelcolor='orange')
ax1t.set_ylim(0, 100)
lb_ma = daily_lb.set_index('trade_date')['long_bias'].rolling(7, min_periods=1).mean()
ax1.plot(lb_ma.index, lb_ma.values, color='steelblue', linewidth=1.5, label='Long Bias (7d MA)')
ax1.axhline(0.5, color='gray', linestyle='--', linewidth=0.8)
ax1.set_ylabel('Long Bias')
ax1.set_ylim(0, 1)
ax1.set_title('Long Bias vs Fear/Greed Index')
l1, lb1 = ax1.get_legend_handles_labels()
l2, lb2 = ax1t.get_legend_handles_labels()
ax1.legend(l1 + l2, lb1 + lb2, loc='upper left', fontsize=9)

ax2 = axes[1]
ax2t = ax2.twinx()
ax2t.fill_between(fg_ts['date'], fg_ts['value'], alpha=0.15, color='orange')
ax2t.set_ylabel('Fear/Greed Index', color='orange')
ax2t.tick_params(axis='y', labelcolor='orange')
ax2t.set_ylim(0, 100)
vol_ma = daily_vol.set_index('trade_date')['volume'].rolling(7, min_periods=1).mean()
ax2.fill_between(vol_ma.index, vol_ma.values / 1e6, alpha=0.6, color='mediumpurple', label='Daily Volume (7d MA, $M)')
ax2.set_ylabel('Volume ($ Millions)')
ax2.set_title('Trading Volume vs Fear/Greed Index')
ax2.legend(loc='upper left', fontsize=9)
ax2.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
plt.setp(ax2.xaxis.get_majorticklabels(), rotation=30, ha='right')
plt.tight_layout()
plt.savefig('charts/fig3_longbias_volume_timeseries.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: charts/fig3_longbias_volume_timeseries.png")

# ── B3. Segmentation ─────────────────────────────────────────────────────────
print("\n" + "-" * 65)
print("B3. Trader Segmentation")
print("-" * 65)

med_size = acct_summary['avg_size_usd'].median()
acct_summary['size_segment'] = np.where(
    acct_summary['avg_size_usd'] >= med_size, 'Large Position', 'Small Position')

med_freq = acct_summary['trades_per_day'].median()
acct_summary['freq_segment'] = np.where(
    acct_summary['trades_per_day'] >= med_freq, 'Frequent', 'Infrequent')

acct_summary['winner_segment'] = pd.cut(
    acct_summary['win_rate'],
    bins=[0, 0.45, 0.65, 1.01],
    labels=['Losing Bias', 'Balanced', 'Consistent Winner'],
    right=False,
)

print("\nSegment 1 - Position Size:")
print(acct_summary.groupby('size_segment')[
    ['total_pnl', 'win_rate', 'avg_trade_pnl', 'trades_per_day']
].mean().round(2).to_string())

print("\nSegment 2 - Trade Frequency:")
print(acct_summary.groupby('freq_segment')[
    ['total_pnl', 'win_rate', 'avg_trade_pnl', 'avg_size_usd']
].mean().round(2).to_string())

print("\nSegment 3 - Win Rate Profile:")
print(acct_summary.groupby('winner_segment')[
    ['total_pnl', 'n_trades', 'avg_size_usd', 'trades_per_day']
].mean().round(2).to_string())

# ── Figure 4: Segmentation bar charts ────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Fig 4 — Trader Segmentation: Average Total PnL', fontsize=14, fontweight='bold')

for ax, (seg_col, title) in zip(axes, [
    ('size_segment',   'Seg 1: Position Size'),
    ('freq_segment',   'Seg 2: Trade Frequency'),
    ('winner_segment', 'Seg 3: Win Rate Profile'),
]):
    seg_data = acct_summary.groupby(seg_col)['total_pnl'].mean()
    colors = ['#3498db', '#e67e22', '#9b59b6'][:len(seg_data)]
    bars = ax.bar(seg_data.index.astype(str), seg_data.values,
                  color=colors, edgecolor='black', alpha=0.85)
    ax.axhline(0, color='gray', linewidth=0.8)
    ax.set_title(title)
    ax.set_ylabel('Avg Total PnL (USD)')
    for bar, val in zip(bars, seg_data.values):
        offset = abs(val) * 0.04 if val > 0 else -abs(val) * 0.12
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + offset,
                f'${val:,.0f}', ha='center', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig('charts/fig4_segmentation.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: charts/fig4_segmentation.png")

# ── Figure 5: Segment performance by sentiment ────────────────────────────────
seg_lookup = acct_summary.set_index('Account')[['size_segment', 'freq_segment', 'winner_segment']]
fg_pnl_seg = fg_pnl.join(seg_lookup, on='Account')

fig, axes = plt.subplots(2, 2, figsize=(14, 9))
fig.suptitle('Fig 5 — Segment Performance on Fear vs Greed Days',
             fontsize=14, fontweight='bold')

combos = [
    ('size_segment',   'daily_pnl',   'Daily PnL (USD)'),
    ('freq_segment',   'win_rate',    'Win Rate'),
    ('winner_segment', 'daily_pnl',   'Daily PnL (USD)'),
    ('size_segment',   'max_loss_abs','Worst Loss (USD)'),
]
for ax, (seg_col, metric, ylabel) in zip(axes.flat, combos):
    try:
        sub = fg_pnl_seg.dropna(subset=[seg_col, metric])
        groups = sorted(sub[seg_col].unique())
        x = np.arange(len(groups))
        width = 0.35
        for i, (sent, c) in enumerate([('Fear', FEAR_COLOR), ('Greed', GREED_COLOR)]):
            means = [sub[(sub[seg_col] == g) & (sub['sentiment'] == sent)][metric].mean()
                     for g in groups]
            ax.bar(x + i * width - width / 2, means, width,
                   label=sent, color=c, alpha=0.8, edgecolor='black')
        ax.set_xticks(x)
        ax.set_xticklabels([str(g) for g in groups], rotation=15, ha='right', fontsize=9)
        ax.set_title(f'{seg_col.replace("_segment", "")} -> {ylabel}')
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=9)
        ax.axhline(0, color='gray', linewidth=0.6)
    except Exception as e:
        ax.text(0.5, 0.5, f'Insufficient data', transform=ax.transAxes, ha='center', va='center')

plt.tight_layout()
plt.savefig('charts/fig5_segment_sentiment.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: charts/fig5_segment_sentiment.png")

# ── Figure 6: Strategy illustration ──────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Fig 6 — Strategy Illustration', fontsize=14, fontweight='bold')

ax = axes[0]
ax.set_title("Strategy 1: Consistent Winners Dominate Across Both Regimes\n(but advantage widens on Fear days)")
try:
    sub1 = fg_pnl_seg.dropna(subset=['winner_segment'])
    grp1 = sub1.groupby(['winner_segment', 'sentiment'])['daily_pnl'].mean().unstack(fill_value=0)
    grp1.plot(kind='bar', ax=ax, color=[FEAR_COLOR, GREED_COLOR, NEUTRAL_COLOR][:len(grp1.columns)],
              edgecolor='black', alpha=0.85)
    ax.axhline(0, color='gray', linewidth=0.8)
    ax.set_ylabel('Mean Daily PnL (USD)')
    ax.set_xlabel('')
    ax.tick_params(axis='x', rotation=15)
    ax.legend(title='Sentiment', fontsize=9)
except Exception as e:
    ax.text(0.5, 0.5, 'Chart unavailable', transform=ax.transAxes, ha='center', va='center')

ax = axes[1]
ax.set_title("Strategy 2: Position Sizing Behavior by Sentiment\n(Traders naturally size down in Fear — reinforce this rule)")
try:
    grp2 = fg_beh.groupby('sentiment').agg(avg_size=('avg_size_usd', 'mean'), long_b=('long_bias', 'mean'))
    grp2 = grp2.loc[['Fear', 'Greed']]
    bars = ax.bar(['Fear', 'Greed'], grp2['avg_size'],
                  color=[FEAR_COLOR, GREED_COLOR], alpha=0.8, edgecolor='black')
    ax.set_ylabel('Avg Position Size (USD)')
    ax.set_ylim(0, grp2['avg_size'].max() * 1.35)
    for bar, val in zip(bars, grp2['avg_size']):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 100,
                f'${val:,.0f}', ha='center', fontsize=10, fontweight='bold')
    ax2b = ax.twinx()
    ax2b.plot(['Fear', 'Greed'], grp2['long_b'], 'o--', color='navy', linewidth=2, markersize=8, label='Long Bias')
    ax2b.set_ylabel('Long Bias', color='navy')
    ax2b.tick_params(axis='y', labelcolor='navy')
    ax2b.set_ylim(0, 1)
except Exception as e:
    ax.text(0.5, 0.5, 'Chart unavailable', transform=ax.transAxes, ha='center', va='center')

plt.tight_layout()
plt.savefig('charts/fig6_strategy_illustration.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: charts/fig6_strategy_illustration.png")

# ── Insight numbers ───────────────────────────────────────────────────────────
fear_pnl_mean  = fg_pnl[fg_pnl['sentiment'] == 'Fear']['daily_pnl'].mean()
greed_pnl_mean = fg_pnl[fg_pnl['sentiment'] == 'Greed']['daily_pnl'].mean()
fear_wr   = fg_pnl[fg_pnl['sentiment'] == 'Fear']['win_rate'].mean()
greed_wr  = fg_pnl[fg_pnl['sentiment'] == 'Greed']['win_rate'].mean()
fear_size = fg_beh[fg_beh['sentiment'] == 'Fear']['avg_size_usd'].mean()
greed_size= fg_beh[fg_beh['sentiment'] == 'Greed']['avg_size_usd'].mean()
fear_lb   = fg_beh[fg_beh['sentiment'] == 'Fear']['long_bias'].mean()
greed_lb  = fg_beh[fg_beh['sentiment'] == 'Greed']['long_bias'].mean()
fear_nt   = fg_beh[fg_beh['sentiment'] == 'Fear']['n_trades'].mean()
greed_nt  = fg_beh[fg_beh['sentiment'] == 'Greed']['n_trades'].mean()

print("\n" + "=" * 70)
print("INSIGHT EVIDENCE TABLE")
print("=" * 70)
print(f"{'Metric':<35} {'Fear':>12} {'Greed':>12} {'Delta':>10}")
print("-" * 70)
rows = [
    ("Mean Daily PnL (USD)",         fear_pnl_mean,  greed_pnl_mean, f'{(greed_pnl_mean-fear_pnl_mean):+,.0f}'),
    ("Mean Win Rate (%)",            fear_wr*100,    greed_wr*100,   f'{(greed_wr-fear_wr)*100:+.1f}pp'),
    ("Mean Avg Position Size (USD)", fear_size,      greed_size,     f'{(greed_size-fear_size):+,.0f}'),
    ("Mean Long Bias",               fear_lb,        greed_lb,       f'{(greed_lb-fear_lb):+.3f}'),
    ("Mean Trades / Day",            fear_nt,        greed_nt,       f'{(greed_nt-fear_nt):+.2f}'),
]
for name, fv, gv, delta in rows:
    print(f"  {name:<33} {fv:>12.2f} {gv:>12.2f} {delta:>10}")
print("=" * 70)

# =============================================================================
# BONUS — PREDICTIVE MODEL
# =============================================================================
print("\n" + "=" * 65)
print("BONUS — PREDICTIVE MODEL")
print("=" * 65)

feat_df = combined.copy()
feat_df = feat_df.sort_values(['Account', 'trade_date'])
feat_df['next_day_pnl'] = feat_df.groupby('Account')['daily_pnl'].shift(-1)
feat_df['target'] = (feat_df['next_day_pnl'] > 0).astype(int)
feat_df = feat_df.dropna(subset=['next_day_pnl', 'target'])

sent_map = {'Fear': 0, 'Neutral': 0.5, 'Greed': 1}
feat_df['sentiment_enc'] = feat_df['sentiment'].map(sent_map).fillna(0.5)
feat_df['win_rate_3d'] = feat_df.groupby('Account')['win_rate'].transform(
    lambda x: x.shift(1).rolling(3, min_periods=1).mean())
feat_df['pnl_ma_3d'] = feat_df.groupby('Account')['daily_pnl'].transform(
    lambda x: x.shift(1).rolling(3, min_periods=1).mean())

FEATURES = [
    'daily_pnl', 'win_rate', 'n_closing', 'max_loss_abs',
    'avg_trade_pnl', 'n_trades', 'avg_size_usd', 'long_bias',
    'pct_crossed', 'sentiment_enc', 'fg_value', 'win_rate_3d', 'pnl_ma_3d',
]
feat_clean = feat_df.dropna(subset=FEATURES + ['target'])
X = feat_clean[FEATURES].values
y = feat_clean['target'].values

print(f"Samples: {len(X):,}  Positive rate: {y.mean()*100:.1f}%")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
models = {
    'Logistic Regression': make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)),
    'Gradient Boosting':   GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42),
}

print(f"\n{'Model':<25} {'ROC-AUC':>10} {'Accuracy':>10}")
print("-" * 50)
for name, model in models.items():
    auc = cross_val_score(model, X, y, cv=cv, scoring='roc_auc').mean()
    acc = cross_val_score(model, X, y, cv=cv, scoring='accuracy').mean()
    print(f"  {name:<23} {auc:>10.3f} {acc:>10.3f}")

# Train for feature importance
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
gb = GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42)
gb.fit(X_tr, y_tr)

importance_df = pd.DataFrame({'feature': FEATURES, 'importance': gb.feature_importances_}).sort_values('importance')

fig, ax = plt.subplots(figsize=(9, 6))
ax.barh(importance_df['feature'], importance_df['importance'],
        color='steelblue', edgecolor='black', alpha=0.85)
ax.set_title('Fig 7 — Feature Importance: Next-Day Profitability Prediction\n(Gradient Boosting)', fontsize=12, fontweight='bold')
ax.set_xlabel('Feature Importance')
plt.tight_layout()
plt.savefig('charts/fig7_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: charts/fig7_feature_importance.png")

y_pred = gb.predict(X_te)
print("\nTest Set Classification Report:")
print(classification_report(y_te, y_pred, target_names=['Not Profitable', 'Profitable']))

# ── Save output tables ────────────────────────────────────────────────────────
daily_pnl.to_csv('output/daily_pnl_with_sentiment.csv', index=False)
acct_summary.to_csv('output/account_summary.csv', index=False)
importance_df.to_csv('output/model_feature_importance.csv', index=False)

print("\n" + "=" * 65)
print("ANALYSIS COMPLETE")
print("Charts saved in: charts/")
print("Output CSVs in:  output/")
print("=" * 65)
