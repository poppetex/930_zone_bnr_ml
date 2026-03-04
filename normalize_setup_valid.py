#!/usr/bin/env python3
"""Normalize Setup Valid column in combined training data"""

import pandas as pd
from pathlib import Path

# Path
combined_path = Path("/Users/radhikaarora/Documents/Trading ML/New Project/normalized_trades_v7_plus_nov24_jan24.csv")

print("=" * 80)
print("NORMALIZING SETUP VALID COLUMN")
print("=" * 80)
print()

# Load combined data
df = pd.read_csv(combined_path)
print(f"Loaded: {len(df)} trades")
print(f"Current Setup Valid value counts:")
print(df['Setup Valid'].value_counts(dropna=False))
print()

# Count NaN before normalization
nan_before = df['Setup Valid'].isna().sum()
print(f"NaN values before normalization: {nan_before}")
print()

# Normalize Setup Valid:
# If Invalid Reason has a value → Setup Valid = 'no'
# If Invalid Reason is NaN/empty AND Valid Reason has a value → Setup Valid = 'yes'
# Otherwise keep existing value

for idx in df.index:
    if pd.isna(df.loc[idx, 'Setup Valid']):
        # Has invalid reason → invalid trade
        if pd.notna(df.loc[idx, 'Invalid Reason']) and df.loc[idx, 'Invalid Reason'].strip():
            df.loc[idx, 'Setup Valid'] = 'no'
        # Has valid reason → valid trade
        elif pd.notna(df.loc[idx, 'Valid Reason']) and df.loc[idx, 'Valid Reason'].strip():
            df.loc[idx, 'Setup Valid'] = 'yes'
        # Neither reason → assume valid (was profitable or no issues noted)
        else:
            df.loc[idx, 'Setup Valid'] = 'yes'

# Save
df.to_csv(combined_path, index=False)

nan_after = df['Setup Valid'].isna().sum()
print(f"NaN values after normalization: {nan_after}")
print(f"Setup Valid value counts after:")
print(df['Setup Valid'].value_counts(dropna=False))
print()

# Verify
valid_count = (df['Setup Valid'] == 'yes').sum()
invalid_count = (df['Setup Valid'] == 'no').sum()
print(f"Total valid trades: {valid_count}")
print(f"Total invalid trades: {invalid_count}")
print()
print("=" * 80)
print("COMPLETE!")
print("=" * 80)
