#!/usr/bin/env python3
"""
Show concrete examples of how pivot levels are calculated
Focus on trades with wide stops to understand the structure
"""

import pandas as pd

# Load one of the worst pivot stop cases
trades_path = "/Users/radhikaarora/Documents/Trading ML/New Project/output/v7_plus_nov24_dec_feb/oos_2025_12_trades_ml_first.csv"
trades_df = pd.read_csv(trades_path)

# Find wide stop trades
pivot_stops = trades_df[trades_df['exit_reason'] == 'pivot_stop_close_1m'].copy()
pivot_stops['distance'] = (pivot_stops['exit_price'] - pivot_stops['entry_price']).abs()

# Show worst examples
worst_5 = pivot_stops.nlargest(5, 'distance')

print("=" * 140)
print("CONCRETE EXAMPLES OF PIVOT CALCULATION")
print("=" * 140)
print()

print("Top 5 Widest Pivot Stops (shows structure definition issue):")
print()

for idx, row in worst_5.iterrows():
    print(f"Trade: {row['date']}")
    print(f"  Side: {row['side'].upper()}")
    print(f"  Entry Price: {row['entry_price']:.2f}")
    print(f"  Exit Price (Pivot Level): {row['exit_price']:.2f}")
    print(f"  Distance: {row['distance']:.2f} points")
    print(f"  Loss: ${row['pnl_dollars']:.2f}")
    print(f"  Entry Time: {row['entry_ts']}")
    print()

    # Analyze the structure
    side = row['side']
    entry_price = row['entry_price']
    pivot_level = row['exit_price']

    if side == 'long':
        print(f"  Analysis:")
        print(f"    Entry was LONG at {entry_price:.2f}")
        print(f"    Pivot stop placed at {pivot_level:.2f} (below entry)")
        print(f"    This means the pullback LOW reached {pivot_level:.2f}")
        print(f"    Market pulled back {row['distance']:.2f} points before reversing back up")
        print(f"    Stop was hit on the way back up (price bounced off {pivot_level:.2f} and closed above it)")
    else:
        print(f"  Analysis:")
        print(f"    Entry was SHORT at {entry_price:.2f}")
        print(f"    Pivot stop placed at {pivot_level:.2f} (above entry)")
        print(f"    This means the pullback HIGH reached {pivot_level:.2f}")
        print(f"    Market pulled back {row['distance']:.2f} points before reversing back down")
        print(f"    Stop was hit on the way back down (price bounced off {pivot_level:.2f} and closed below it)")

    print()
    print("-" * 140)
    print()

print()
print("KEY QUESTION:")
print("-" * 140)
print()
print("For these trades, the pullback extended very far from entry:")
print("  - Market broke structure")
print("  - Pulled back deeply during consolidation")
print("  - By the time your entry triggered, the pullback extreme was 50-80+ points away")
print()
print("Should the pivot stop be based on:")
print("  A) The entire consolidation period (current behavior) → wide stops, big losses")
print("  B) Just the immediate pullback structure (1-3 bars) → tighter stops")
print("  C) Entry price ± fixed offset → deterministic stops")
print()
print("Which makes sense for your trading?")
print()
