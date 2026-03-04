#!/usr/bin/env python3
"""Compare v5 (no invalid examples) vs v7 (with invalid examples in training)."""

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

        if os.path.exists(trades_file):
            trades = pd.read_csv(trades_file)
            all_trades.append(trades)

        with open(report_file) as f:
            report = json.load(f)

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
    print("=" * 100)
    print("COMPARISON: V5 (No Invalid Examples) vs V7 (With Invalid Examples)")
    print("=" * 100)
    print()

    v5_dir = "/Users/radhikaarora/Documents/Trading ML/New Project/output/walkforward_v5_no_daybnrfail"
    v7_dir = "/Users/radhikaarora/Documents/Trading ML/New Project/output/walkforward_v7_with_invalid"

    print("V5: Trained on 118 valid trades only")
    v5 = aggregate_results(v5_dir, "V5")

    print(f"  Total Trades:      {v5['total_trades']}")
    print(f"  Wins:              {v5['wins']} ({100*v5['win_rate']:.1f}%)")
    print(f"  Losses:            {v5['losses']}")
    print(f"  Total P&L:         ${v5['total_pnl']:,.0f}")
    print(f"  Avg P&L/Trade:     ${v5['avg_pnl']:.2f}")
    print()

    print("V7: Trained on 118 valid + 66 invalid examples (184 total)")
    v7 = aggregate_results(v7_dir, "V7")

    if v7['total_trades'] == 0:
        print("  V7 backtest not ready yet - still running...")
        return

    print(f"  Total Trades:      {v7['total_trades']}")
    print(f"  Wins:              {v7['wins']} ({100*v7['win_rate']:.1f}%)")
    print(f"  Losses:            {v7['losses']}")
    print(f"  Total P&L:         ${v7['total_pnl']:,.0f}")
    print(f"  Avg P&L/Trade:     ${v7['avg_pnl']:.2f}")
    print()

    print("=" * 100)
    print("COMPARISON")
    print("=" * 100)

    trade_diff = v7['total_trades'] - v5['total_trades']
    wr_diff = v7['win_rate'] - v5['win_rate']
    pnl_diff = v7['total_pnl'] - v5['total_pnl']

    print(f"  Trades:            {trade_diff:+3d} ({100*trade_diff/v5['total_trades']:+.1f}%)")
    print(f"  Win Rate:          {wr_diff*100:+.1f}% (from {100*v5['win_rate']:.1f}% → {100*v7['win_rate']:.1f}%)")
    print(f"  Total P&L:         ${pnl_diff:+,.0f} ({100*pnl_diff/v5['total_pnl']:+.1f}%)")
    print(f"  Avg P&L/Trade:     ${v7['avg_pnl'] - v5['avg_pnl']:+.2f}")
    print()

    # Monthly breakdown
    print("=" * 100)
    print("MONTHLY BREAKDOWN")
    print("=" * 100)
    print(f"{'Month':<12} {'V5 Trades':>10} {'V5 P&L':>12} {'V7 Trades':>10} {'V7 P&L':>12} {'Δ Trades':>10} {'Δ P&L':>12}")
    print("-" * 100)

    for v5_month, v7_month in zip(v5['monthly_stats'], v7['monthly_stats']):
        month = v5_month['month']
        v5_t = v5_month['trades']
        v5_p = v5_month['pnl']
        v7_t = v7_month['trades']
        v7_p = v7_month['pnl']

        print(f"{month:<12} {v5_t:>10.0f} ${v5_p:>11,.0f} {v7_t:>10.0f} ${v7_p:>11,.0f} " +
              f"{v7_t - v5_t:>10.0f} ${v7_p - v5_p:>11,.0f}")

    print("-" * 100)
    print(f"{'TOTAL':<12} {v5['total_trades']:>10.0f} ${v5['total_pnl']:>11,.0f} {v7['total_trades']:>10.0f} " +
          f"${v7['total_pnl']:>11,.0f} {v7['total_trades'] - v5['total_trades']:>10.0f} " +
          f"${v7['total_pnl'] - v5['total_pnl']:>11,.0f}")
    print()

    # Analysis
    print("=" * 100)
    print("ANALYSIS")
    print("=" * 100)
    print()

    if pnl_diff > 500:
        print(f"✓✓ STRONG IMPROVEMENT: +${pnl_diff:,.0f} P&L")
        print(f"   Adding invalid examples taught the model to be MORE selective")
        print(f"   Trades reduced by {abs(trade_diff)}, but quality improved significantly")
    elif pnl_diff > 0:
        print(f"✓ IMPROVEMENT: +${pnl_diff:,.0f} P&L")
        print(f"   Invalid examples helped refine model decisions")
    elif pnl_diff > -500:
        print(f"≈ MARGINAL: {pnl_diff:+,.0f} P&L (within noise)")
        print(f"   Invalid examples had minimal impact")
    else:
        print(f"✗ DEGRADATION: {pnl_diff:,.0f} P&L")
        print(f"   Adding invalid examples may have over-constrained the model")

    print()


if __name__ == "__main__":
    main()
