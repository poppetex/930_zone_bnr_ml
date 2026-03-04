#!/usr/bin/env python3
"""
Analyze wave and momentum patterns in V7+ historical trades.
Engineer features to identify when to exit based on:
1. Wave count (how many directional moves completed)
2. Momentum strength (RSI, MACD, rate of change)
3. Consolidation vs real rejection
4. Entry-point distance (trades near consolidation should hold)
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import timedelta

# Load market data
print("=" * 160)
print("WAVE & MOMENTUM ANALYSIS - V7+ HISTORICAL TRADES")
print("=" * 160)
print()

bars_30s = pd.read_csv("/Users/radhikaarora/Documents/Trading ML/Input Data/market/mnq_30s.csv")
bars_1m = pd.read_csv("/Users/radhikaarora/Documents/Trading ML/Input Data/market/mnq_1m.csv")

# Convert timestamps
bars_30s["timestamp"] = pd.to_datetime(bars_30s["timestamp"], utc=True).dt.tz_localize(None)
bars_1m["timestamp"] = pd.to_datetime(bars_1m["timestamp"], utc=True).dt.tz_localize(None)

# Load trades
trade_files = [
    ("/Users/radhikaarora/Documents/Trading ML/New Project/output/v7_plus_jul_aug/oos_2025_07_trades_ml_first.csv", "2025-07"),
    ("/Users/radhikaarora/Documents/Trading ML/New Project/output/v7_plus_jul_aug/oos_2025_08_trades_ml_first.csv", "2025-08"),
    ("/Users/radhikaarora/Documents/Trading ML/New Project/output/v7_plus_nov24_sep_nov/oos_2025_09_trades_ml_first.csv", "2025-09"),
]

all_trades = []
for file_path, month in trade_files:
    try:
        df = pd.read_csv(file_path)
        all_trades.append(df)
    except:
        pass

trades_df = pd.concat(all_trades, ignore_index=True)

print(f"Analyzing {len(trades_df)} trades...")
print()

# Calculate momentum features for each trade
def calculate_wave_and_momentum(trade_row, bars_30s_data, bars_1m_data):
    """Calculate wave count and momentum features for a trade"""

    entry_ts = pd.to_datetime(trade_row['entry_ts'])
    exit_ts = pd.to_datetime(trade_row['exit_ts'])
    side = trade_row['side']
    entry_price = trade_row['entry_price']
    exit_price = trade_row['exit_price']
    pnl = trade_row['pnl_dollars']

    # Get 30-second bars during the trade
    trade_bars = bars_30s_data[
        (bars_30s_data['timestamp'] >= entry_ts) &
        (bars_30s_data['timestamp'] <= exit_ts)
    ].copy()

    if len(trade_bars) < 2:
        return None

    # Calculate wave count: count direction reversals
    closes = trade_bars['close'].values
    waves = 0
    direction = None

    for i in range(1, len(closes)):
        if side == 'long':
            if closes[i] > closes[i-1] and direction != 'up':
                waves += 1
                direction = 'up'
            elif closes[i] < closes[i-1] and direction != 'down':
                waves += 1
                direction = 'down'
        else:  # short
            if closes[i] < closes[i-1] and direction != 'down':
                waves += 1
                direction = 'down'
            elif closes[i] > closes[i-1] and direction != 'up':
                waves += 1
                direction = 'up'

    # Calculate momentum: RSI-like
    deltas = np.diff(closes)
    gains = np.sum(deltas[deltas > 0])
    losses = np.sum(np.abs(deltas[deltas < 0]))
    rs = gains / (losses + 0.01)  # Avoid division by zero

    # Calculate range
    if side == 'long':
        range_from_entry = (exit_price - entry_price)
        max_price = trade_bars['high'].max()
        min_price = trade_bars['low'].min()
        mfe = max_price - entry_price  # Max favorable excursion
        mae = entry_price - min_price  # Max adverse excursion
    else:
        range_from_entry = (entry_price - exit_price)
        max_price = trade_bars['high'].max()
        min_price = trade_bars['low'].min()
        mfe = entry_price - min_price
        mae = max_price - entry_price

    # Calculate momentum change (did momentum fade?)
    mid_point = len(closes) // 2
    first_half_mom = rs if mid_point < 2 else None
    if mid_point > 0:
        first_deltas = np.diff(closes[:mid_point])
        first_gains = np.sum(first_deltas[first_deltas > 0])
        first_losses = np.sum(np.abs(first_deltas[first_deltas < 0]))
        first_half_mom = first_gains / (first_losses + 0.01)
    else:
        first_half_mom = np.nan

    second_half_deltas = np.diff(closes[mid_point:])
    second_gains = np.sum(second_half_deltas[second_half_deltas > 0])
    second_losses = np.sum(np.abs(second_half_deltas[second_half_deltas < 0]))
    second_half_mom = second_gains / (second_losses + 0.01)

    momentum_decline = first_half_mom - second_half_mom if first_half_mom and not np.isnan(first_half_mom) else 0

    return {
        'entry_ts': entry_ts,
        'exit_ts': exit_ts,
        'side': side,
        'pnl_dollars': pnl,
        'bars_in_trade': len(trade_bars),
        'wave_count': waves,
        'momentum_rs': rs,
        'momentum_decline': momentum_decline,
        'mfe_points': mfe,
        'mae_points': mae,
        'range_points': abs(range_from_entry),
        'exit_reason': trade_row['exit_reason'],
    }

# Analyze all trades
features_list = []
for idx, row in trades_df.iterrows():
    features = calculate_wave_and_momentum(row, bars_30s, bars_1m)
    if features:
        features_list.append(features)

features_df = pd.DataFrame(features_list)

print("-" * 160)
print("WAVE ANALYSIS - HOW MANY WAVES BEFORE EXIT?")
print("-" * 160)
print()

for wave_count in sorted(features_df['wave_count'].unique()):
    wave_trades = features_df[features_df['wave_count'] == wave_count]
    wins = (wave_trades['pnl_dollars'] > 0).sum()
    wins_pct = wins / len(wave_trades) * 100 if len(wave_trades) > 0 else 0
    total_pnl = wave_trades['pnl_dollars'].sum()
    avg_pnl = wave_trades['pnl_dollars'].mean()
    avg_bars = wave_trades['bars_in_trade'].mean()

    print(f"{int(wave_count)} waves: {len(wave_trades):3d} trades | WR: {wins_pct:5.1f}% | P&L: ${total_pnl:>8.2f} | Avg: ${avg_pnl:>7.2f} | Bars: {avg_bars:4.1f}")

print()
print("-" * 160)
print("MOMENTUM ANALYSIS - DOES MOMENTUM FADE?")
print("-" * 160)
print()

features_df['momentum_strength'] = pd.cut(features_df['momentum_rs'],
                                          bins=[0, 0.5, 1.0, 2.0, 10],
                                          labels=['Weak (<0.5)', 'Moderate (0.5-1.0)', 'Strong (1.0-2.0)', 'Very Strong (>2.0)'])

for strength in ['Weak (<0.5)', 'Moderate (0.5-1.0)', 'Strong (1.0-2.0)', 'Very Strong (>2.0)']:
    strength_trades = features_df[features_df['momentum_strength'] == strength]
    if len(strength_trades) == 0:
        continue

    wins = (strength_trades['pnl_dollars'] > 0).sum()
    wins_pct = wins / len(strength_trades) * 100
    total_pnl = strength_trades['pnl_dollars'].sum()
    avg_pnl = strength_trades['pnl_dollars'].mean()
    avg_waves = strength_trades['wave_count'].mean()

    print(f"{strength:20s}: {len(strength_trades):3d} trades | WR: {wins_pct:5.1f}% | P&L: ${total_pnl:>8.2f} | Avg: ${avg_pnl:>7.2f} | Avg Waves: {avg_waves:3.1f}")

print()
print("-" * 160)
print("CONSOLIDATION DETECTION - MFE/MAE RATIO")
print("-" * 160)
print()

features_df['mfe_mae_ratio'] = features_df['mfe_points'] / (features_df['mae_points'] + 0.1)

print("Higher ratio = big swing after initial pullback = consolidation trade")
print()

for ratio_level in ['Small (<0.5)', 'Tight (0.5-1.0)', 'Moderate (1.0-2.0)', 'Wide (>2.0)']:
    if ratio_level == 'Small (<0.5)':
        ratio_trades = features_df[features_df['mfe_mae_ratio'] < 0.5]
    elif ratio_level == 'Tight (0.5-1.0)':
        ratio_trades = features_df[(features_df['mfe_mae_ratio'] >= 0.5) & (features_df['mfe_mae_ratio'] < 1.0)]
    elif ratio_level == 'Moderate (1.0-2.0)':
        ratio_trades = features_df[(features_df['mfe_mae_ratio'] >= 1.0) & (features_df['mfe_mae_ratio'] < 2.0)]
    else:
        ratio_trades = features_df[features_df['mfe_mae_ratio'] >= 2.0]

    if len(ratio_trades) == 0:
        continue

    wins = (ratio_trades['pnl_dollars'] > 0).sum()
    wins_pct = wins / len(ratio_trades) * 100
    total_pnl = ratio_trades['pnl_dollars'].sum()
    avg_pnl = ratio_trades['pnl_dollars'].mean()

    print(f"{ratio_level:20s}: {len(ratio_trades):3d} trades | WR: {wins_pct:5.1f}% | P&L: ${total_pnl:>8.2f} | Avg: ${avg_pnl:>7.2f}")

print()
print("-" * 160)
print("OPTIMAL WAVE/MOMENTUM EXIT CONDITIONS")
print("-" * 160)
print()

# Find conditions where exits were most profitable
profitable = features_df[features_df['pnl_dollars'] > 50]
losing = features_df[features_df['pnl_dollars'] < -50]

if len(profitable) > 0:
    print("Top Winners (>$50 profit) characteristics:")
    print(f"  Avg waves: {profitable['wave_count'].mean():.1f}")
    print(f"  Avg momentum RS: {profitable['momentum_rs'].mean():.2f}")
    print(f"  Avg bars in trade: {profitable['bars_in_trade'].mean():.1f}")
    print(f"  Avg MFE/MAE ratio: {profitable['mfe_mae_ratio'].mean():.2f}")
    print()

if len(losing) > 0:
    print("Big Losers (<-$50 loss) characteristics:")
    print(f"  Avg waves: {losing['wave_count'].mean():.1f}")
    print(f"  Avg momentum RS: {losing['momentum_rs'].mean():.2f}")
    print(f"  Avg bars in trade: {losing['bars_in_trade'].mean():.1f}")
    print(f"  Avg MFE/MAE ratio: {losing['mfe_mae_ratio'].mean():.2f}")

print()
print("=" * 160)
print("INSIGHTS FOR WAVE/MOMENTUM EXIT RULES")
print("=" * 160)
print()
print("Rules to implement:")
print("1. Exit when wave_count >= 3 AND momentum_rs < threshold (weakness after third wave)")
print("2. Exit when momentum_decline > threshold (momentum fading)")
print("3. Exit when MFE/MAE ratio > 2.0 AND wave_count >= 2 (consolidation then rejection)")
print("4. DO NOT exit if bars_in_trade < 5 (consolidation period - let it run)")
print()

