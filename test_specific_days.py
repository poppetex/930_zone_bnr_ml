#!/usr/bin/env python3
"""Test backtest on specific days with new max_stop_loss_cap priority."""

import pandas as pd
import numpy as np
from datetime import datetime, date

def test_jan_22_26():
    """Test Jan 22, 2026 trades with new max_stop_loss_cap logic."""
    
    jan_feb_30s = pd.read_csv("data/mnq_30s_jan_feb_2026.csv")
    jan_feb_30s['timestamp'] = pd.to_datetime(jan_feb_30s['timestamp']).dt.tz_localize(None)
    
    # Get trades from backtest output for this day
    trades = pd.read_csv("output/oos_xgb_with_wave_momentum/oos_2026_01_trades_ml_first.csv")
    jan_22_trades = trades[trades['date'] == '2026-01-22']
    
    print("="*70)
    print("TESTING: January 22, 2026")
    print("="*70)
    
    if jan_22_trades.empty:
        print("No trades found for Jan 22, 2026")
        return
    
    print(f"\nFound {len(jan_22_trades)} trades\n")
    
    total_old = 0
    total_new = 0
    
    for idx, trade in jan_22_trades.iterrows():
        entry_price = trade['entry_price']
        old_exit = trade['exit_price']
        side = trade['side']
        old_exit_reason = trade['exit_reason']
        
        # Calculate old P&L
        if side == 'long':
            old_pnl = (old_exit - entry_price) * 2.0
        else:
            old_pnl = (entry_price - old_exit) * 2.0
        
        # Get market data for this day
        day_data = jan_feb_30s[jan_feb_30s['timestamp'].dt.date == pd.Timestamp('2026-01-22').date()].copy()
        
        # Find entry and simulate forward
        entry_time = None
        for _, row in day_data.iterrows():
            if row['low'] <= entry_price <= row['high']:
                entry_time = row['timestamp']
                break
        
        if entry_time is None:
            print(f"Trade {idx}: Could not find entry time")
            continue
        
        # Simulate forward from entry
        post_entry = day_data[day_data['timestamp'] > entry_time].copy()
        new_exit_price = old_exit
        new_exit_time = None
        new_exit_reason = old_exit_reason
        new_pnl = old_pnl
        
        max_loss_dollars = 110.0
        point_value = 2.0
        max_loss_points = max_loss_dollars / point_value
        
        for _, row in post_entry.iterrows():
            if side == 'long':
                worst_price = row['low']
                loss_points = entry_price - worst_price
            else:
                worst_price = row['high']
                loss_points = worst_price - entry_price
            
            loss_dollars = loss_points * point_value
            
            if loss_dollars > max_loss_dollars:
                # New logic: exit at this bar's close
                new_exit_price = row['close']
                new_exit_time = row['timestamp']
                new_exit_reason = "max_stop_loss_cap"
                
                if side == 'long':
                    new_pnl = (new_exit_price - entry_price) * 2.0
                else:
                    new_pnl = (entry_price - new_exit_price) * 2.0
                break
        
        print(f"{side.upper()} Trade:")
        print(f"  Entry: {entry_price}")
        print(f"  Old exit: {old_exit} @ {old_exit_time} ({old_exit_reason})")
        print(f"  Old P&L: ${old_pnl:.2f}")
        
        if new_exit_reason != old_exit_reason:
            print(f"  → New exit: {new_exit_price:.2f} @ {new_exit_time} ({new_exit_reason})")
            print(f"  → New P&L: ${new_pnl:.2f}")
            print(f"  → Improvement: ${new_pnl - old_pnl:.2f} ✓")
        else:
            print(f"  → No change (max cap not triggered)")
        print()
        
        total_old += old_pnl
        total_new += new_pnl
    
    print(f"Day total: ${total_old:.2f} → ${total_new:.2f}")
    print(f"Daily improvement: ${total_new - total_old:.2f}")

if __name__ == "__main__":
    test_jan_22_26()
