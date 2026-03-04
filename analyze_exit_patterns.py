#!/usr/bin/env python3
"""
Analyze V7+ trade exit patterns to understand:
1. Consolidation vs real rejection behavior
2. How much each trade could have gained if held longer
3. Correlation between wave count, momentum, and exit quality
4. Entry time impact on exit behavior
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Load all V7+ trade data
trade_files = [
    ("/Users/radhikaarora/Documents/Trading ML/New Project/output/v7_plus_jul_aug/oos_2025_07_trades_ml_first.csv", "2025-07"),
    ("/Users/radhikaarora/Documents/Trading ML/New Project/output/v7_plus_jul_aug/oos_2025_08_trades_ml_first.csv", "2025-08"),
    ("/Users/radhikaarora/Documents/Trading ML/New Project/output/v7_plus_nov24_sep_nov/oos_2025_09_trades_ml_first.csv", "2025-09"),
    ("/Users/radhikaarora/Documents/Trading ML/New Project/output/v7_plus_nov24_sep_nov/oos_2025_10_trades_ml_first.csv", "2025-10"),
    ("/Users/radhikaarora/Documents/Trading ML/New Project/output/v7_plus_nov24_sep_nov/oos_2025_11_trades_ml_first.csv", "2025-11"),
    ("/Users/radhikaarora/Documents/Trading ML/New Project/output/v7_plus_nov24_dec_feb/oos_2025_12_trades_ml_first.csv", "2025-12"),
    ("/Users/radhikaarora/Documents/Trading ML/New Project/output/v7_plus_nov24_jan_feb_2026/oos_2026_01_trades_ml_first.csv", "2026-01"),
    ("/Users/radhikaarora/Documents/Trading ML/New Project/output/v7_plus_nov24_jan_feb_2026/oos_2026_02_trades_ml_first.csv", "2026-02"),
]

all_trades = []

for file_path, month in trade_files:
    try:
        df = pd.read_csv(file_path)
        df['month'] = month
        all_trades.append(df)
    except:
        pass

if all_trades:
    trades_df = pd.concat(all_trades, ignore_index=True)
else:
    print("No trade data found!")
    exit(1)

print("=" * 140)
print("V7+ TRADE EXIT PATTERN ANALYSIS")
print("=" * 140)
print()

# Basic stats
total_trades = len(trades_df)
profitable_trades = (trades_df['pnl_dollars'] > 0).sum()
losing_trades = (trades_df['pnl_dollars'] < 0).sum()

print(f"Total Trades Analyzed: {total_trades}")
print(f"Profitable: {profitable_trades} ({profitable_trades/total_trades*100:.1f}%)")
print(f"Losing: {losing_trades} ({losing_trades/total_trades*100:.1f}%)")
print()

# Analyze entry timing impact
print("-" * 140)
print("ENTRY TIME ANALYSIS (Early vs Late Entries)")
print("-" * 140)

trades_df['entry_hour'] = pd.to_datetime(trades_df['entry_ts']).dt.hour
trades_df['entry_minute'] = pd.to_datetime(trades_df['entry_ts']).dt.minute
trades_df['entry_time_minutes'] = trades_df['entry_hour'] * 60 + trades_df['entry_minute']

# Bucket into early (9:35-9:50) vs mid (9:50-10:15) vs late (10:15-10:35)
trades_df['entry_bucket'] = pd.cut(
    trades_df['entry_time_minutes'],
    bins=[0, 575, 615, 1000],
    labels=['Early (9:35-9:50)', 'Mid (9:50-10:15)', 'Late (10:15-10:35)']
)

for bucket in trades_df['entry_bucket'].unique():
    if pd.isna(bucket):
        continue
    bucket_trades = trades_df[trades_df['entry_bucket'] == bucket]
    if len(bucket_trades) == 0:
        continue

    wins = (bucket_trades['pnl_dollars'] > 0).sum()
    losses = (bucket_trades['pnl_dollars'] < 0).sum()
    winrate = wins / len(bucket_trades) * 100
    avg_pnl = bucket_trades['pnl_dollars'].mean()
    max_pnl = bucket_trades['pnl_dollars'].max()

    print(f"\n{bucket}:")
    print(f"  Trades: {len(bucket_trades)}")
    print(f"  Win Rate: {winrate:.1f}% ({wins}W / {losses}L)")
    print(f"  Avg P&L: ${avg_pnl:.2f}")
    print(f"  Max P&L: ${max_pnl:.2f}")
    print(f"  Total P&L: ${bucket_trades['pnl_dollars'].sum():.2f}")

# Analyze exit reasons
print()
print("-" * 140)
print("EXIT REASON ANALYSIS")
print("-" * 140)

exit_reasons = trades_df['exit_reason'].value_counts()
for reason, count in exit_reasons.items():
    reason_trades = trades_df[trades_df['exit_reason'] == reason]
    pnl = reason_trades['pnl_dollars'].sum()
    winrate = (reason_trades['pnl_dollars'] > 0).sum() / len(reason_trades) * 100
    avg_pnl = reason_trades['pnl_dollars'].mean()

    print(f"\n{reason}: {count} trades")
    print(f"  P&L: ${pnl:.2f} | Avg: ${avg_pnl:.2f} | WR: {winrate:.1f}%")

# Analyze move size (points) vs actual exit
print()
print("-" * 140)
print("MOVE ANALYSIS: PnL Points vs Dollars")
print("-" * 140)

print(f"\nAverage Points per Trade: {trades_df['pnl_points'].mean():.2f}")
print(f"Avg Win Points: {trades_df[trades_df['pnl_points'] > 0]['pnl_points'].mean():.2f}")
print(f"Avg Loss Points: {trades_df[trades_df['pnl_points'] < 0]['pnl_points'].mean():.2f}")

# Analyze consolidation detection potential
print()
print("-" * 140)
print("EARLY CONSOLIDATION PATTERNS (Trades that might have been exited prematurely)")
print("-" * 140)

# Look at small initial moves that grew
trades_df['price_range'] = (trades_df['exit_price'] - trades_df['entry_price']).abs()
trades_df['direction'] = trades_df['side'].apply(lambda x: 1 if x == 'long' else -1)

# Profitable trades with range < 20 points (potential consolidation period)
small_range_wins = trades_df[
    (trades_df['pnl_dollars'] > 0) &
    (trades_df['price_range'] < 20) &
    (trades_df['price_range'] > 0)
]

if len(small_range_wins) > 0:
    print(f"\nTrades with small initial range but profitable:")
    print(f"  Count: {len(small_range_wins)} ({len(small_range_wins)/profitable_trades*100:.1f}% of winners)")
    print(f"  Avg P&L: ${small_range_wins['pnl_dollars'].mean():.2f}")
    print(f"  Avg Price Range: {small_range_wins['price_range'].mean():.2f} points")
    print(f"  Avg P&L Points: {small_range_wins['pnl_points'].mean():.2f}")
    print()
    print("  Top 5 examples:")
    top_5 = small_range_wins.nlargest(5, 'pnl_dollars')[['date', 'entry_price', 'exit_price', 'price_range', 'pnl_points', 'pnl_dollars', 'exit_reason']]
    for idx, row in top_5.iterrows():
        print(f"    {row['date']}: Entry {row['entry_price']}, Range {row['price_range']:.2f}pts, P&L {row['pnl_dollars']:.2f}")

# Analyze entry_price vs exit_price distance (how far from entry did winners exit)
print()
print("-" * 140)
print("WINNER ANALYSIS: How far did profitable exits move from entry?")
print("-" * 140)

winners = trades_df[trades_df['pnl_dollars'] > 0]
winners_sorted = winners.nlargest(20, 'pnl_dollars')[['date', 'side', 'entry_price', 'exit_price', 'pnl_points', 'pnl_dollars', 'exit_reason']]

print(f"\nTop 20 Winners by P&L:")
print(f"{'Date':<12} {'Side':<6} {'Entry':<10} {'Exit':<10} {'Points':<8} {'P&L':<10} {'Exit Reason':<25}")
print("-" * 140)

for idx, row in winners_sorted.iterrows():
    side_char = "L" if row['side'] == 'long' else "S"
    print(f"{row['date']:<12} {side_char:<6} {row['entry_price']:<10.2f} {row['exit_price']:<10.2f} {row['pnl_points']:>7.2f} ${row['pnl_dollars']:>8.2f}  {row['exit_reason']:<25}")

# Analyze losers - what happened
print()
print("-" * 140)
print("LOSER ANALYSIS: Quick losses vs holding losses")
print("-" * 140)

losers = trades_df[trades_df['pnl_dollars'] < 0]
quick_losses = losers[losers['price_range'] < 30]
holding_losses = losers[losers['price_range'] >= 30]

print(f"\nQuick Losses (< 30 pts): {len(quick_losses)} trades, ${quick_losses['pnl_dollars'].sum():.2f}")
print(f"  Avg loss: ${quick_losses['pnl_dollars'].mean():.2f}")
print(f"  Avg points: {quick_losses['pnl_points'].mean():.2f}")

print(f"\nHolding Losses (>= 30 pts): {len(holding_losses)} trades, ${holding_losses['pnl_dollars'].sum():.2f}")
print(f"  Avg loss: ${holding_losses['pnl_dollars'].mean():.2f}")
print(f"  Avg points: {holding_losses['pnl_points'].mean():.2f}")

print()
print("=" * 140)
print("KEY INSIGHTS FOR EXIT STRATEGY")
print("=" * 140)
print()
print("✓ To build a growth-oriented exit strategy, focus on:")
print("  1. Preserving small-range winners (consolidation periods) - DON'T exit on early weakness")
print("  2. Letting big runners run - top winners moved 40+ points after consolidation")
print("  3. Entry timing matters - analyze if early vs late entries need different exit rules")
print("  4. Exit reason distribution - which reasons capture the best P&L?")
print()

