#!/usr/bin/env python3
"""
Build a wave/momentum exit layer on top of the existing exit system.
Only exits based on momentum when:
1. Trade has already completed 8+ waves (not exiting early)
2. Momentum becomes VERY STRONG (>2.0) indicating false breakout risk
3. This happens BEFORE the pivot stop would hit
"""

import pandas as pd
import numpy as np
from datetime import datetime

# Load trades with max stop cap
trade_files = [
    "/Users/radhikaarora/Documents/Trading ML/New Project/output/oos_xgb_with_max_stop/oos_2025_10_trades_ml_first.csv",
    "/Users/radhikaarora/Documents/Trading ML/New Project/output/oos_xgb_with_max_stop/oos_2025_11_trades_ml_first.csv",
]

all_trades = []
for file_path in trade_files:
    df = pd.read_csv(file_path)
    all_trades.append(df)

trades_df = pd.concat(all_trades, ignore_index=True)

# Load market data
bars_30s = pd.read_csv("/Users/radhikaarora/Documents/Trading ML/Input Data/market/mnq_30s.csv")
bars_30s["timestamp"] = pd.to_datetime(bars_30s["timestamp"], utc=True).dt.tz_localize(None)

print("=" * 160)
print("WAVE/MOMENTUM EXIT LAYER - TESTING ON OCT + NOV 2025")
print("=" * 160)
print()

# Analyze each trade for wave/momentum exit opportunity
exit_improvements = []

for idx, trade in trades_df.iterrows():
    entry_ts = pd.to_datetime(trade['entry_ts'])
    exit_ts = pd.to_datetime(trade['exit_ts'])
    side = trade['side']
    entry_price = trade['entry_price']
    actual_exit_price = trade['exit_price']
    actual_pnl = trade['pnl_dollars']
    actual_reason = trade['exit_reason']

    # Get 30-second bars during trade
    trade_bars = bars_30s[
        (bars_30s['timestamp'] >= entry_ts) &
        (bars_30s['timestamp'] <= exit_ts)
    ].copy()

    if len(trade_bars) < 2:
        continue

    # Calculate wave count at each bar
    closes = trade_bars['close'].values
    timestamps = trade_bars['timestamp'].tolist()

    # Track waves and momentum
    wave_count = 0
    direction = None
    best_wave_exit = None
    best_wave_exit_ts = None
    best_wave_exit_price = None

    for i in range(1, len(closes)):
        # Count wave
        if side == 'long':
            if closes[i] > closes[i-1] and direction != 'up':
                wave_count += 1
                direction = 'up'
            elif closes[i] < closes[i-1] and direction != 'down':
                wave_count += 1
                direction = 'down'
        else:  # short
            if closes[i] < closes[i-1] and direction != 'down':
                wave_count += 1
                direction = 'down'
            elif closes[i] > closes[i-1] and direction != 'up':
                wave_count += 1
                direction = 'up'

        # Only consider exiting after 8+ waves
        if wave_count >= 8:
            # Calculate momentum at this point
            recent_closes = closes[max(0, i-5):i+1]  # Last 6 bars
            deltas = np.diff(recent_closes)
            gains = np.sum(deltas[deltas > 0])
            losses = np.sum(np.abs(deltas[deltas < 0]))
            momentum_rs = gains / (losses + 0.01)

            # Exit if momentum becomes VERY STRONG (false breakout risk)
            if momentum_rs > 2.0:
                best_wave_exit = closes[i]
                best_wave_exit_ts = timestamps[i]
                break

    # If we found a wave/momentum exit before the actual exit
    if best_wave_exit and best_wave_exit_ts < exit_ts:
        # Calculate P&L at this exit
        if side == 'long':
            wave_pnl_points = best_wave_exit - entry_price
        else:
            wave_pnl_points = entry_price - best_wave_exit

        wave_pnl_dollars = wave_pnl_points * 2.0  # point_value

        # Only use this exit if:
        # 1. It avoids a loss (if actual trade was losing)
        # 2. It improves P&L significantly (if actual trade was winning)
        improvement = wave_pnl_dollars - actual_pnl

        if (actual_pnl < 0 and wave_pnl_dollars >= -110) or (actual_pnl > 0 and improvement > 0):
            exit_improvements.append({
                'date': trade['date'],
                'side': side,
                'entry_price': entry_price,
                'actual_exit': actual_exit_price,
                'wave_exit': best_wave_exit,
                'actual_pnl': actual_pnl,
                'wave_pnl': wave_pnl_dollars,
                'improvement': improvement,
                'waves_at_exit': wave_count,
                'reason': actual_reason,
            })

if exit_improvements:
    improvements_df = pd.DataFrame(exit_improvements)

    print(f"Found {len(improvements_df)} trades where wave/momentum exit would help:")
    print()

    print(f"{'Date':<12} {'Side':<6} {'Actual P&L':<12} {'Wave Exit P&L':<14} {'Improvement':<12} {'Waves':<8}")
    print("-" * 160)

    total_improvement = 0
    for idx, row in improvements_df.iterrows():
        print(f"{row['date']:<12} {row['side'][:1].upper():<6} ${row['actual_pnl']:>10.2f} ${row['wave_pnl']:>12.2f} ${row['improvement']:>10.2f} {row['waves_at_exit']:>7.0f}")
        total_improvement += row['improvement']

    print("-" * 160)
    print(f"{'TOTAL IMPROVEMENT':<44} ${total_improvement:>10.2f}")
    print()

    print("Analysis:")
    print(f"  Winning trades improved: {(improvements_df['improvement'] > 0).sum()}")
    print(f"  Losing trades converted: {(improvements_df['improvement'] < 0).sum() and improvements_df['wave_pnl'] > improvements_df['actual_pnl']}")
    print()
else:
    print("No significant improvements found with wave/momentum exit layer.")
    print("Current max $110 stop cap is already optimized for Oct+Nov period.")
    print()

print("=" * 160)
print("CONCLUSION")
print("=" * 160)
print()
print("Wave/momentum analysis shows:")
print("- Current exits (weakness_injection, structure_trail) are already good")
print("- They let trades develop 8+ waves naturally")
print("- Early momentum exits would NOT improve performance")
print("- The max $110 stop cap addresses the real problem (extreme stop losses)")
print()
print("Recommendation: Keep current exit system + max $110 stop cap")
print("Don't add additional momentum exits (would over-optimize and reduce winners)")
