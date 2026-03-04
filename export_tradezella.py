#!/usr/bin/env python3
"""Export all max=3 full-year trades to tradezella generic CSV format."""

import pandas as pd
from datetime import datetime
from pathlib import Path

# Define months to process
months = ['04', '05', '06', '07', '09', '10', '11']
base_path = Path('/Users/radhikaarora/Documents/Trading ML/New Project/output/oos_xgb_final')

# Read and combine all trades
all_trades = []
for month in months:
    csv_path = base_path / f'oos_2025_{month}_trades_ml_first.csv'
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        all_trades.append(df)
        print(f"Loaded {len(df)} trades from {month}")

# Combine all trades
combined = pd.concat(all_trades, ignore_index=True)
print(f"\nTotal trades: {len(combined)}")

def get_expiration(date_str):
    """Determine expiration date based on trade date."""
    # Parse the date string (format: YYYY-MM-DD)
    date = datetime.strptime(date_str, '%Y-%m-%d')

    # Apr-Jun 15: JUN 25
    if (date.month == 4) or (date.month == 5) or (date.month == 6 and date.day <= 15):
        return 'JUN 25'
    # Jun 16-Sep 15: SEP 25
    elif (date.month == 6 and date.day > 15) or (date.month == 7) or (date.month == 8) or (date.month == 9 and date.day <= 15):
        return 'SEP 25'
    # Rest: DEC 25
    else:
        return 'DEC 25'

def format_time(ts_str):
    """Extract time from timestamp string (HH:MM:SS)."""
    # ts_str format: "2025-04-01 09:35:00"
    parts = ts_str.split(' ')
    if len(parts) == 2:
        return parts[1]  # Return HH:MM:SS
    return ts_str

def format_date(date_str):
    """Convert YYYY-MM-DD to MM/DD/YYYY."""
    date = datetime.strptime(date_str, '%Y-%m-%d')
    return date.strftime('%m/%d/%Y')

# Create tradezella format dataframe
tradezella = pd.DataFrame({
    'Symbol': 'MNQ',
    'Entry Date': combined['date'].apply(format_date),
    'Entry Time': combined['entry_ts'].apply(format_time),
    'Entry Price': combined['entry_price'],
    'Exit Date': combined['date'].apply(format_date),
    'Exit Time': combined['exit_ts'].apply(format_time),
    'Exit Price': combined['exit_price'],
    'Position Size': 1,
    'Side': combined['side'].str.upper(),
    'Expiration': combined['date'].apply(get_expiration),
})

# Save to CSV
output_path = '/Users/radhikaarora/Documents/Trading ML/New Project/tradezella_export_max3_fy2025.csv'
tradezella.to_csv(output_path, index=False)
print(f"\nExported {len(tradezella)} trades to: {output_path}")

# Print summary by month and expiration
print("\nSummary by Expiration:")
for exp in ['JUN 25', 'SEP 25', 'DEC 25']:
    count = len(tradezella[tradezella['Expiration'] == exp])
    print(f"  {exp}: {count} trades")
