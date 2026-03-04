#!/usr/bin/env python3
"""Export V7 trades to Tradezella generic format."""

import os
import pandas as pd
from datetime import datetime

def load_all_trades(results_dir: str) -> pd.DataFrame:
    """Load all trades from all months."""
    months = ["2025-07", "2025-08", "2025-09", "2025-10", "2025-11", "2025-12"]
    all_trades = []
    
    for month in months:
        month_underscore = month.replace("-", "_")
        trades_file = os.path.join(results_dir, f"oos_{month_underscore}_trades_ml_first.csv")
        
        if os.path.exists(trades_file):
            trades = pd.read_csv(trades_file)
            all_trades.append(trades)
    
    return pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()

def export_to_tradezella(trades_df: pd.DataFrame, output_path: str):
    """Export trades to Tradezella generic CSV format."""
    
    # Map columns from backtest output to Tradezella format
    tradezella = pd.DataFrame()
    
    # Standard Tradezella columns
    tradezella['Instrument'] = 'MNQ'  # Micro NQ
    tradezella['Side'] = trades_df['side'].str.upper() if 'side' in trades_df.columns else 'BUY'
    
    # Date/Time columns - need to parse from open_dt
    if 'open_dt' in trades_df.columns:
        tradezella['Open Date'] = pd.to_datetime(trades_df['open_dt']).dt.strftime('%m/%d/%Y')
        tradezella['Open Time'] = pd.to_datetime(trades_df['open_dt']).dt.strftime('%H:%M:%S')
    else:
        tradezella['Open Date'] = ''
        tradezella['Open Time'] = ''
    
    if 'close_dt' in trades_df.columns:
        tradezella['Close Date'] = pd.to_datetime(trades_df['close_dt']).dt.strftime('%m/%d/%Y')
        tradezella['Close Time'] = pd.to_datetime(trades_df['close_dt']).dt.strftime('%H:%M:%S')
    else:
        tradezella['Close Date'] = tradezella['Open Date']
        tradezella['Close Time'] = ''
    
    # Price/PnL columns
    tradezella['Entry Price'] = trades_df['entry_price'] if 'entry_price' in trades_df.columns else 0
    tradezella['Exit Price'] = trades_df['exit_price'] if 'exit_price' in trades_df.columns else 0
    tradezella['P&L'] = trades_df['pnl'] if 'pnl' in trades_df.columns else 0
    tradezella['Status'] = tradezella['P&L'].apply(lambda x: 'Win' if x > 0 else ('Loss' if x < 0 else 'Breakeven'))
    
    # Save to CSV
    tradezella.to_csv(output_path, index=False)
    print(f"✓ Exported {len(tradezella)} trades to: {output_path}")

def main():
    v7_dir = "/Users/radhikaarora/Documents/Trading ML/New Project/output/walkforward_v7_with_invalid"
    output_path = "/Users/radhikaarora/Documents/Trading ML/New Project/v7_trades_tradezella.csv"
    
    print("Loading V7 trades...")
    v7_trades = load_all_trades(v7_dir)
    
    print(f"Loaded {len(v7_trades)} trades")
    print(f"Columns available: {v7_trades.columns.tolist()}")
    print()
    
    export_to_tradezella(v7_trades, output_path)
    
    # Show sample
    print("\nSample of exported trades:")
    print(v7_trades[['open_dt', 'close_dt', 'side', 'entry_price', 'exit_price', 'pnl']].head(10))

if __name__ == "__main__":
    main()
