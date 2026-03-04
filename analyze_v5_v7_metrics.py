#!/usr/bin/env python3
"""Calculate profit factor and reward-to-risk for V5 vs V7."""

import json
import os
import pandas as pd

BASE_DIR = "/Users/radhikaarora/Documents/Trading ML/New Project"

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

def calculate_metrics(trades_df: str) -> dict:
    """Calculate profit factor, reward/risk, and other metrics."""
    if trades_df.empty:
        return {}
    
    # Assuming 'pnl' column exists
    pnl_col = 'pnl' if 'pnl' in trades_df.columns else None
    if not pnl_col:
        # Try other column names
        for col in trades_df.columns:
            if 'pnl' in col.lower() or 'profit' in col.lower():
                pnl_col = col
                break
    
    if not pnl_col:
        print(f"Available columns: {trades_df.columns.tolist()}")
        return {}
    
    pnl = trades_df[pnl_col]
    
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    breakeven = pnl[pnl == 0]
    
    gross_profit = wins.sum() if len(wins) > 0 else 0
    gross_loss = abs(losses.sum()) if len(losses) > 0 else 0
    
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
    
    avg_win = wins.mean() if len(wins) > 0 else 0
    avg_loss = abs(losses.mean()) if len(losses) > 0 else 0
    
    reward_risk_ratio = avg_win / avg_loss if avg_loss > 0 else float('inf')
    
    return {
        "total_trades": len(trades_df),
        "winning_trades": len(wins),
        "losing_trades": len(losses),
        "breakeven_trades": len(breakeven),
        "win_rate": 100 * len(wins) / len(trades_df) if len(trades_df) > 0 else 0,
        "gross_profit": gross_profit,
        "gross_loss": gross_loss,
        "net_pnl": pnl.sum(),
        "profit_factor": profit_factor,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "reward_risk_ratio": reward_risk_ratio,
        "max_win": wins.max() if len(wins) > 0 else 0,
        "max_loss": losses.min() if len(losses) > 0 else 0,
        "std_dev": pnl.std(),
    }

def main():
    print("=" * 100)
    print("PROFIT FACTOR & REWARD-TO-RISK ANALYSIS: V5 vs V7")
    print("=" * 100)
    print()
    
    v5_dir = "/Users/radhikaarora/Documents/Trading ML/New Project/output/walkforward_v5_no_daybnrfail"
    v7_dir = "/Users/radhikaarora/Documents/Trading ML/New Project/output/walkforward_v7_with_invalid"
    
    print("Loading V5 trades...")
    v5_trades = load_all_trades(v5_dir)
    v5_metrics = calculate_metrics(v5_trades)
    
    print("Loading V7 trades...")
    v7_trades = load_all_trades(v7_dir)
    v7_metrics = calculate_metrics(v7_trades)
    
    print()
    print("V5 METRICS (Baseline - No Invalid Examples)")
    print("-" * 100)
    print(f"  Total Trades:         {v5_metrics['total_trades']}")
    print(f"  Wins:                 {v5_metrics['winning_trades']} ({v5_metrics['win_rate']:.1f}%)")
    print(f"  Losses:               {v5_metrics['losing_trades']}")
    print(f"  Breakeven:            {v5_metrics['breakeven_trades']}")
    print()
    print(f"  Gross Profit:         ${v5_metrics['gross_profit']:,.2f}")
    print(f"  Gross Loss:           ${v5_metrics['gross_loss']:,.2f}")
    print(f"  Net P&L:              ${v5_metrics['net_pnl']:,.2f}")
    print()
    print(f"  Avg Win:              ${v5_metrics['avg_win']:.2f}")
    print(f"  Avg Loss:             ${v5_metrics['avg_loss']:.2f}")
    print(f"  Max Win:              ${v5_metrics['max_win']:.2f}")
    print(f"  Max Loss:             ${v5_metrics['max_loss']:.2f}")
    print()
    print(f"  PROFIT FACTOR:        {v5_metrics['profit_factor']:.2f}")
    print(f"  REWARD/RISK RATIO:    {v5_metrics['reward_risk_ratio']:.2f}")
    print(f"  Std Dev:              ${v5_metrics['std_dev']:.2f}")
    print()
    
    print("V7 METRICS (With Invalid Examples)")
    print("-" * 100)
    print(f"  Total Trades:         {v7_metrics['total_trades']}")
    print(f"  Wins:                 {v7_metrics['winning_trades']} ({v7_metrics['win_rate']:.1f}%)")
    print(f"  Losses:               {v7_metrics['losing_trades']}")
    print(f"  Breakeven:            {v7_metrics['breakeven_trades']}")
    print()
    print(f"  Gross Profit:         ${v7_metrics['gross_profit']:,.2f}")
    print(f"  Gross Loss:           ${v7_metrics['gross_loss']:,.2f}")
    print(f"  Net P&L:              ${v7_metrics['net_pnl']:,.2f}")
    print()
    print(f"  Avg Win:              ${v7_metrics['avg_win']:.2f}")
    print(f"  Avg Loss:             ${v7_metrics['avg_loss']:.2f}")
    print(f"  Max Win:              ${v7_metrics['max_win']:.2f}")
    print(f"  Max Loss:             ${v7_metrics['max_loss']:.2f}")
    print()
    print(f"  PROFIT FACTOR:        {v7_metrics['profit_factor']:.2f}")
    print(f"  REWARD/RISK RATIO:    {v7_metrics['reward_risk_ratio']:.2f}")
    print(f"  Std Dev:              ${v7_metrics['std_dev']:.2f}")
    print()
    
    print("=" * 100)
    print("COMPARISON")
    print("=" * 100)
    pf_diff = v7_metrics['profit_factor'] - v5_metrics['profit_factor']
    rr_diff = v7_metrics['reward_risk_ratio'] - v5_metrics['reward_risk_ratio']
    
    print(f"  Profit Factor:        {v5_metrics['profit_factor']:.2f} → {v7_metrics['profit_factor']:.2f} ({pf_diff:+.2f})")
    print(f"  Reward/Risk Ratio:    {v5_metrics['reward_risk_ratio']:.2f} → {v7_metrics['reward_risk_ratio']:.2f} ({rr_diff:+.2f})")
    print()
    
    if v7_metrics['profit_factor'] > v5_metrics['profit_factor']:
        print(f"✓ PROFIT FACTOR IMPROVED: {pf_diff:+.2f}")
        print(f"  V7 generates ${pf_diff:.2f} gross profit per $1 of gross loss")
    else:
        print(f"✗ PROFIT FACTOR DECLINED: {pf_diff:+.2f}")
        print(f"  V5 was more efficient at generating profit vs loss")
    
    print()
    
    if v7_metrics['reward_risk_ratio'] > v5_metrics['reward_risk_ratio']:
        print(f"✓ REWARD/RISK IMPROVED: {rr_diff:+.2f}")
        print(f"  V7 wins are {rr_diff:.2f} larger relative to losses")
    else:
        print(f"✗ REWARD/RISK DECLINED: {rr_diff:+.2f}")
        print(f"  V5 had better risk-adjusted returns")
    
    print()

if __name__ == "__main__":
    main()
