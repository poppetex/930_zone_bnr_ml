#!/usr/bin/env python3
"""Combine V7+ training data with jan24.csv to create V7++"""

import pandas as pd
from pathlib import Path

# Paths
v7_plus_path = Path("/Users/radhikaarora/Documents/Trading ML/New Project/normalized_trades_v7_plus_nov24.csv")
jan24_path = Path("/Users/radhikaarora/Documents/Trading ML/Input Data/jan24.csv")
output_path = Path("/Users/radhikaarora/Documents/Trading ML/New Project/normalized_trades_v7_plus_nov24_jan24.csv")

print("=" * 80)
print("COMBINING V7+ WITH JAN24.CSV")
print("=" * 80)
print()

# Load V7+
df_v7_plus = pd.read_csv(v7_plus_path)
print(f"✅ Loaded V7+ training data: {len(df_v7_plus)} trades")
print(f"   Columns: {list(df_v7_plus.columns)}")
print()

# Load jan24
df_jan24 = pd.read_csv(jan24_path)
print(f"✅ Loaded jan24.csv: {len(df_jan24)} trades")
print(f"   Columns: {list(df_jan24.columns)}")
print()

# Reorder jan24 columns to match V7+ format
# V7+ order: Open Date,Open Time,Close Time,Duration,Symbol,Side,Net P&L,Price MFE,Price MAE,Position MFE,Position MAE,Executions,Entry Price,Exit Price,Setup Valid,Setup Type,Entry Phase,Chop Context,Strength Grade,Structure Grade,Invalid Reason,Mistakes,Valid Reason,Pivot Quality

jan24_reordered = df_jan24[[
    'Open Date', 'Open Time', 'Close Time', 'Duration', 'Symbol', 'Side',
    'Net P&L', 'Price MFE', 'Price MAE', 'Position MFE', 'Position MAE',
    'Executions', 'Entry Price', 'Exit Price', 'Setup Valid', 'Setup Type',
    'Entry Phase', 'Chop Context', 'Strength Grade', 'Structure Grade',
    'Invalid Reason', 'Mistakes', 'Valid Reason', 'Pivot Quality'
]]

print("✅ Reordered jan24 columns to match V7+ format")
print()

# Combine
df_combined = pd.concat([df_v7_plus, jan24_reordered], ignore_index=True)
print(f"✅ Combined: {len(df_combined)} total trades ({len(df_v7_plus)} V7+ + {len(df_jan24)} jan24)")
print()

# Count valid vs invalid
valid_count = (df_combined['Setup Valid'] == 'yes').sum()
invalid_count = (df_combined['Setup Valid'] == 'no').sum()
print(f"   Valid trades: {valid_count}")
print(f"   Invalid trades: {invalid_count}")
print()

# Save
df_combined.to_csv(output_path, index=False)
print(f"✅ Saved to: {output_path}")
print()

# Show sample dates from jan24 added
print("Sample trades from jan24 addition:")
print(df_combined.iloc[-5:][['Open Date', 'Side', 'Net P&L', 'Setup Valid', 'Invalid Reason']].to_string())
print()
print("=" * 80)
print("COMPLETE!")
print("=" * 80)
