#!/usr/bin/env python3
"""
Analyze pivot stop placement - are stops too far away?
Shows the distance between entry and pivot stop for losing trades.
"""

import pandas as pd
import numpy as np
from pathlib import Path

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

print("=" * 160)
print("PIVOT STOP ANALYSIS - DISTANCE FROM ENTRY")
print("=" * 160)
print()

# Focus on pivot_stop_close_1m trades (those that hit the stop loss)
pivot_stops = trades_df[trades_df['exit_reason'] == 'pivot_stop_close_1m'].copy()

print(f"Total Pivot Stop Hits: {len(pivot_stops)} trades")
print(f"Total P&L on Pivot Stops: ${pivot_stops['pnl_dollars'].sum():.2f}")
print(f"Average Loss: ${pivot_stops['pnl_dollars'].mean():.2f}")
print()

# Calculate distance from entry to exit (pivot level)
pivot_stops['side'] = pivot_stops['side'].fillna('unknown')
pivot_stops['points_from_entry'] = (pivot_stops['exit_price'] - pivot_stops['entry_price']).abs()

print("-" * 160)
print("PIVOT STOP DISTANCE DISTRIBUTION")
print("-" * 160)
print()

print(f"Points from Entry to Stop Level (absolute distance):")
print(f"  Average: {pivot_stops['points_from_entry'].mean():.2f} points")
print(f"  Median: {pivot_stops['points_from_entry'].median():.2f} points")
print(f"  Min: {pivot_stops['points_from_entry'].min():.2f} points")
print(f"  Max: {pivot_stops['points_from_entry'].max():.2f} points")
print(f"  Std Dev: {pivot_stops['points_from_entry'].std():.2f} points")
print()

# Break down by distance buckets
print("Distribution by Distance from Entry:")
buckets = [0, 10, 20, 30, 40, 50, 100, 200]
for i in range(len(buckets) - 1):
    bucket_trades = pivot_stops[
        (pivot_stops['points_from_entry'] >= buckets[i]) &
        (pivot_stops['points_from_entry'] < buckets[i+1])
    ]
    if len(bucket_trades) > 0:
        avg_loss = bucket_trades['pnl_dollars'].mean()
        print(f"  {buckets[i]:3d}-{buckets[i+1]:3d}pts: {len(bucket_trades):2d} trades | Avg loss: ${avg_loss:>8.2f}")

# Analyze by side
print()
print("-" * 160)
print("PIVOT STOPS BY SIDE")
print("-" * 160)
print()

for side in ['long', 'short']:
    side_trades = pivot_stops[pivot_stops['side'] == side]
    if len(side_trades) > 0:
        print(f"{side.upper()}:")
        print(f"  Trades: {len(side_trades)}")
        print(f"  Avg Points from Entry: {side_trades['points_from_entry'].mean():.2f}")
        print(f"  Avg Loss: ${side_trades['pnl_dollars'].mean():.2f}")
        print()

# Worst drawdowns: trades with big adverse moves that exited near breakeven
print()
print("-" * 160)
print("TRADES WITH WIDE DRAWDOWNS (Potential stop placement issue)")
print("-" * 160)
print()

# Look at trades that hit big stops but have small actual P&L loss
# (means they had huge drawdown but recovered)
pivot_stops['drawdown_ratio'] = pivot_stops['points_from_entry'] / (pivot_stops['pnl_points'].abs() + 0.1)

wide_drawdown_trades = pivot_stops[pivot_stops['points_from_entry'] > 30].nlargest(15, 'points_from_entry')

print(f"Trades with Stop > 30 points away from entry (showing stop placement may be too loose):")
print(f"{'Date':<12} {'Side':<6} {'Entry':<10} {'Stop/Exit':<10} {'Distance':<10} {'P&L Points':<12} {'P&L $':<10}")
print("-" * 160)

for idx, row in wide_drawdown_trades.iterrows():
    side_char = "L" if row['side'] == 'long' else "S"
    print(f"{row['date']:<12} {side_char:<6} {row['entry_price']:<10.2f} {row['exit_price']:<10.2f} {row['points_from_entry']:>9.2f}pts {row['pnl_points']:>11.2f}pts ${row['pnl_dollars']:>8.2f}")

print()
print("=" * 160)
print("ANALYSIS & IMPLICATIONS")
print("=" * 160)
print()

avg_stop_dist = pivot_stops['points_from_entry'].mean()
median_stop_dist = pivot_stops['points_from_entry'].median()

print(f"Current Pivot Stop Placement:")
print(f"  Average distance: {avg_stop_dist:.2f} points")
print(f"  Median distance: {median_stop_dist:.2f} points")
print()

print("Issues Identified:")
if avg_stop_dist > 50:
    print(f"  ⚠️  Stops are VERY far away (avg {avg_stop_dist:.1f}pts)")
    print(f"     This allows big drawdowns before triggering stop loss")
    print(f"     Consider tightening pivot level calculation")
elif avg_stop_dist > 30:
    print(f"  ⚠️  Stops are moderately far (avg {avg_stop_dist:.1f}pts)")
    print(f"     Some trades have unnecessary drawdowns")
    print(f"     Review pivot calculation to make it tighter")
else:
    print(f"  ✓ Stops are relatively tight (avg {avg_stop_dist:.1f}pts)")
    print(f"    Stop placement seems reasonable")

print()
print("Next Steps:")
print("  1. Review the pivot_retracement_pct in feature data")
print("  2. Consider tightening pivot level (closer to entry)")
print("  3. This would reduce drawdowns and improve exit quality")
print()
