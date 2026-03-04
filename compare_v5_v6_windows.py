#!/usr/bin/env python3
"""Compare v5 (10:30 entry gate) vs v6 (11:00 entry, 15:30 exit)."""

from __future__ import annotations

import json
import os

import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def aggregate_results(results_dir: str, version_name: str) -> dict:
    """Aggregate results from all 6 months."""
    months = ["2025-07", "2025-08", "2025-09", "2025-10", "2025-11", "2025-12"]

    all_trades = []
    total_pnl = 0.0
    total_trades = 0
    total_wins = 0
    monthly_stats = []

    for month in months:
        month_underscore = month.replace("-", "_")
        trades_file = os.path.join(results_dir, f"oos_{month_underscore}_trades_ml_first.csv")
        report_file = os.path.join(results_dir, f"oos_{month_underscore}_report_ml_first.json")

        if not os.path.exists(report_file):
            continue

        # Read trades if available
        if os.path.exists(trades_file):
            trades = pd.read_csv(trades_file)
            all_trades.append(trades)

        # Read report
        with open(report_file) as f:
            report = json.load(f)

        # Extract metrics from report
        month_trades = report.get("trades", 0)
        month_pnl = report.get("total_pnl_dollars", 0)
        month_wr = report.get("winrate", 0)

        total_pnl += month_pnl
        total_trades += month_trades
        total_wins += int(month_trades * month_wr)

        monthly_stats.append({
            "month": month,
            "trades": month_trades,
            "pnl": month_pnl,
            "win_rate": month_wr,
        })

    combined = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()
    win_rate = total_wins / total_trades if total_trades > 0 else 0

    return {
        "version": version_name,
        "total_pnl": total_pnl,
        "total_trades": total_trades,
        "wins": total_wins,
        "losses": total_trades - total_wins,
        "win_rate": win_rate,
        "avg_pnl": total_pnl / total_trades if total_trades > 0 else 0,
        "combined_trades": combined,
        "monthly_stats": monthly_stats,
    }


def main():
    print("=" * 90)
    print("COMPARISON: ENTRY WINDOW & EXIT TIME")
    print("=" * 90)
    print()

    v5_dir = "/Users/radhikaarora/Documents/Trading ML/New Project/output/walkforward_v5_no_daybnrfail"
    v6_dir = "/Users/radhikaarora/Documents/Trading ML/New Project/output/walkforward_v6_extended_window"

    print("V5: Entry 09:30-10:30, Exit at 10:35 (hard mid-session exit)")
    v5 = aggregate_results(v5_dir, "V5")

    print(f"  Total Trades:      {v5['total_trades']}")
    print(f"  Wins:              {v5['wins']} ({100*v5['win_rate']:.1f}%)")
    print(f"  Losses:            {v5['losses']}")
    print(f"  Total P&L:         ${v5['total_pnl']:,.0f}")
    print(f"  Avg P&L/Trade:     ${v5['avg_pnl']:.2f}")
    print()

    print("V6: Entry 09:30-11:00 (extended), Exit at 15:30 (end of session)")
    v6 = aggregate_results(v6_dir, "V6")

    print(f"  Total Trades:      {v6['total_trades']}")
    print(f"  Wins:              {v6['wins']} ({100*v6['win_rate']:.1f}%)")
    print(f"  Losses:            {v6['losses']}")
    print(f"  Total P&L:         ${v6['total_pnl']:,.0f}")
    print(f"  Avg P&L/Trade:     ${v6['avg_pnl']:.2f}")
    print()

    print("=" * 90)
    print("COMPARISON")
    print("=" * 90)

    trade_diff = v6['total_trades'] - v5['total_trades']
    wr_diff = v6['win_rate'] - v5['win_rate']
    pnl_diff = v6['total_pnl'] - v5['total_pnl']

    print(f"  Additional Trades: {trade_diff:+3d} ({100*trade_diff/v5['total_trades']:+.1f}%)")
    print(f"  Win Rate Change:   {wr_diff*100:+.1f}% (from {100*v5['win_rate']:.1f}% → {100*v6['win_rate']:.1f}%)")
    print(f"  Total P&L Change:  ${pnl_diff:+,.0f} ({100*pnl_diff/v5['total_pnl']:+.1f}%)")
    print(f"  Avg P&L/Trade:     ${v6['avg_pnl'] - v5['avg_pnl']:+.2f}")
    print()

    # Monthly breakdown
    print("=" * 90)
    print("MONTHLY BREAKDOWN")
    print("=" * 90)
    print(f"{'Month':<12} {'V5 Trades':>10} {'V5 P&L':>12} {'V6 Trades':>10} {'V6 P&L':>12} {'Δ Trades':>10} {'Δ P&L':>12}")
    print("-" * 90)

    for v5_month, v6_month in zip(v5['monthly_stats'], v6['monthly_stats']):
        month = v5_month['month']
        v5_t = v5_month['trades']
        v5_p = v5_month['pnl']
        v6_t = v6_month['trades']
        v6_p = v6_month['pnl']

        print(f"{month:<12} {v5_t:>10.0f} ${v5_p:>11,.0f} {v6_t:>10.0f} ${v6_p:>11,.0f} " +
              f"{v6_t - v5_t:>10.0f} ${v6_p - v5_p:>11,.0f}")

    print("-" * 90)
    print(f"{'TOTAL':<12} {v5['total_trades']:>10.0f} ${v5['total_pnl']:>11,.0f} {v6['total_trades']:>10.0f} " +
          f"${v6['total_pnl']:>11,.0f} {v6['total_trades'] - v5['total_trades']:>10.0f} " +
          f"${v6['total_pnl'] - v5['total_pnl']:>11,.0f}")
    print()

    # Recommendation
    print("=" * 90)
    print("ANALYSIS")
    print("=" * 90)

    if pnl_diff > 0:
        print(f"✓ EXTENDED WINDOW improves P&L by ${pnl_diff:,.0f}")
        print(f"  Extra {trade_diff} trades from 11:00 AM window contribute ${pnl_diff:,.0f}")
        if wr_diff >= 0:
            print(f"  Win rate also improves: {wr_diff*100:+.1f}%")
        else:
            print(f"  Win rate slightly declines ({wr_diff*100:.1f}%), but absolute P&L more than compensates")
    elif pnl_diff < 0:
        print(f"✗ EXTENDED WINDOW reduces P&L by ${abs(pnl_diff):,.0f}")
        print(f"  The {trade_diff} additional late trades hurt more than they help")
    else:
        print(f"≈ No significant P&L difference")

    print()


if __name__ == "__main__":
    main()
