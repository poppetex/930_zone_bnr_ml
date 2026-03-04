#!/usr/bin/env python3
"""Analyze V7 OOS trades to see BNR structure quality."""

import os
import pandas as pd

BASE_DIR = "/Users/radhikaarora/Documents/Trading ML/New Project"

def main():
    print("=" * 100)
    print("V7 OOS TRADES - ANALYZING BNR STRUCTURE QUALITY")
    print("=" * 100)
    print()
    
    # Load all V7 OOS trades
    months = ["2025-07", "2025-08", "2025-09", "2025-10", "2025-11", "2025-12"]
    all_trades = []
    
    for month in months:
        month_underscore = month.replace("-", "_")
        trades_file = os.path.join(
            f"{BASE_DIR}/output/walkforward_v7_with_invalid",
            f"oos_{month_underscore}_trades_ml_first.csv"
        )
        
        if os.path.exists(trades_file):
            trades = pd.read_csv(trades_file)
            all_trades.append(trades)
    
    if not all_trades:
        print("No V7 OOS trades found!")
        return
    
    v7_trades = pd.concat(all_trades, ignore_index=True)
    
    print(f"Total V7 OOS trades: {len(v7_trades)}")
    print()
    
    # Show the structure-related columns
    print("SHOWING STRUCTURE COLUMNS FOR EACH TRADE:")
    print()
    print("Key columns to look at:")
    print("  - entry_before_rebreak: 1 = entered BEFORE rebreak (good), 0 = entered AFTER rebreak (late)")
    print("  - pivot_retracement_pct: How far price pulled back into pivot zone")
    print("  - first_break_seen: Whether the 930 zone was broken first")
    print()
    
    structure_cols = [
        'entry_ts', 'side', 'entry_price', 'exit_price',
        'first_break_seen', 'entry_before_rebreak', 'pivot_retracement_pct',
        'pivot_level', 'p_valid', 'p_win', 'pnl_dollars'
    ]
    
    # Filter to columns that exist
    cols_to_show = [c for c in structure_cols if c in v7_trades.columns]
    
    print("All V7 OOS Trades:")
    print()
    for idx, trade in v7_trades.iterrows():
        entry_before = int(trade.get('entry_before_rebreak', 0))
        retr = float(trade.get('pivot_retracement_pct', 0))
        pnl = float(trade.get('pnl_dollars', 0))
        p_valid = float(trade.get('p_valid', 0))
        
        status = "✓ WIN" if pnl > 0 else "✗ LOSS"
        rebreak_status = "BEFORE REBREAK (good)" if entry_before == 1 else "AFTER REBREAK (late - chasing)"
        
        print(f"Trade {idx+1}: {trade['side'].upper():5s} @ {trade['entry_price']:8.2f} → {trade['exit_price']:8.2f}  |  " +
              f"P&L: ${pnl:7.2f} {status:10s}  |  " +
              f"Rebreak: {rebreak_status}  |  " +
              f"Retr: {retr:.2f}  |  " +
              f"p_valid: {p_valid:.2f}")
    
    print()
    print("=" * 100)
    print("STRUCTURE QUALITY SUMMARY")
    print("=" * 100)
    print()
    
    before_rebreak = (v7_trades['entry_before_rebreak'] == 1).sum()
    after_rebreak = (v7_trades['entry_before_rebreak'] == 0).sum()
    
    print(f"Trades BEFORE rebreak (good BNR structure):  {before_rebreak} ({100*before_rebreak/len(v7_trades):.1f}%)")
    print(f"Trades AFTER rebreak (momentum chasing):     {after_rebreak} ({100*after_rebreak/len(v7_trades):.1f}%)")
    print()
    
    # Analyze win rates by structure quality
    if before_rebreak > 0:
        before_wins = ((v7_trades['entry_before_rebreak'] == 1) & (v7_trades['pnl_dollars'] > 0)).sum()
        print(f"  Before rebreak trades: {before_wins}/{before_rebreak} wins ({100*before_wins/before_rebreak:.1f}% WR)")
    
    if after_rebreak > 0:
        after_wins = ((v7_trades['entry_before_rebreak'] == 0) & (v7_trades['pnl_dollars'] > 0)).sum()
        print(f"  After rebreak trades:  {after_wins}/{after_rebreak} wins ({100*after_wins/after_rebreak:.1f}% WR)")
    
    print()
    print("=" * 100)
    print("RETRACEMENT ANALYSIS")
    print("=" * 100)
    print()
    
    retr = v7_trades['pivot_retracement_pct'].describe()
    print(f"Retracement percentages (how far back into pivot):")
    print(f"  Mean:   {retr['mean']:.3f}")
    print(f"  Std:    {retr['std']:.3f}")
    print(f"  Min:    {retr['min']:.3f}")
    print(f"  25%:    {retr['25%']:.3f}")
    print(f"  50%:    {retr['50%']:.3f}")
    print(f"  75%:    {retr['75%']:.3f}")
    print(f"  Max:    {retr['max']:.3f}")

if __name__ == "__main__":
    main()
