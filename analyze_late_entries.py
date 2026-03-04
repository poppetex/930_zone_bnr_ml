#!/usr/bin/env python3
"""Analyze why trades are being entered too late (price-relative).

Investigates which features and thresholds allow trades to be approved
despite entering far from the first leg extreme.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def load_data() -> pd.DataFrame:
    """Load features and trades, aligned."""
    features = pd.read_csv(os.path.join(BASE_DIR, "output/v0_930_features.csv"))
    trades = pd.read_csv(os.path.join(BASE_DIR, "normalized_trades.csv"))

    # Align
    features["_open_dt_date"] = pd.to_datetime(features["open_dt"]).dt.date
    trades["_open_date"] = pd.to_datetime(trades["Open Date"]).dt.date
    feature_dates = features["_open_dt_date"].unique()
    trades_filtered = trades[trades["_open_date"].isin(feature_dates)].copy()

    df = features.copy()
    df["setup_valid"] = trades_filtered["Setup Valid"].reset_index(drop=True).values
    df["side"] = trades_filtered["Side"].reset_index(drop=True).values
    df["net_pnl"] = pd.to_numeric(trades_filtered["Net P&L"], errors="coerce")
    df["is_win"] = (df["net_pnl"] > 0).astype(int)

    return df


def analyze_entry_price_position(df: pd.DataFrame):
    """Analyze how far entries are from the first leg extreme."""
    print("=" * 90)
    print("ENTRY PRICE POSITION ANALYSIS")
    print("=" * 90)
    print()

    # Key features for understanding entry position
    features_to_analyze = [
        ("first_leg_extreme", "Entry price vs first leg high/low"),
        ("pivot_level", "Entry price vs pivot level"),
        ("entry_before_rebreak", "Entry before rebreak (0=no, 1=yes)"),
        ("wick_through_other_side_pct", "% wick through opposite side"),
        ("pivot_retracement_pct", "% retracement into pivot"),
        ("close_in_side_1m", "Close position in candle (0=at low, 1=at high)"),
        ("first_break_seen", "First break observed (0=no, 1=yes)"),
    ]

    print("Feature Statistics for APPROVED TRADES (setup_valid='yes'):")
    print("-" * 90)

    approved = df[df["setup_valid"] == "yes"].copy()
    print(f"Total approved trades: {len(approved)} ({100*len(approved)/len(df):.1f}%)")
    print()

    for feature, description in features_to_analyze:
        if feature not in approved.columns:
            continue

        vals = pd.to_numeric(approved[feature], errors="coerce").dropna()
        if len(vals) == 0:
            continue

        print(f"{feature:<30} {description}")
        print(f"  Mean: {vals.mean():>8.3f}  | Median: {vals.median():>8.3f} | " +
              f"Std: {vals.std():>8.3f} | Min: {vals.min():>8.3f} | Max: {vals.max():>8.3f}")

        # Show distribution
        print(f"  Distribution (25/50/75 percentiles): {vals.quantile(0.25):.3f} / " +
              f"{vals.quantile(0.50):.3f} / {vals.quantile(0.75):.3f}")
        print()


def analyze_momentum_features(df: pd.DataFrame):
    """Analyze momentum features that should gate late entries."""
    print("=" * 90)
    print("MOMENTUM FEATURES ANALYSIS (Should penalize momentum decay)")
    print("=" * 90)
    print()

    approved = df[df["setup_valid"] == "yes"].copy()

    momentum_features = [
        ("velocity_30s_2m", "2-min velocity from 30s bars"),
        ("velocity_1m_3m", "3-min velocity from 1m bars"),
        ("velocity_1m_5m", "5-min velocity from 1m bars"),
        ("velocity_1m_10m", "10-min velocity from 1m bars"),
        ("nvelocity_30s_2m", "Normalized 2-min velocity"),
        ("nvelocity_1m_5m", "Normalized 5-min velocity"),
        ("mom30_slope_4", "4-bar 30s momentum slope"),
        ("mom30_slope_10", "10-bar 30s momentum slope"),
        ("mom1_slope_5", "5-bar 1m momentum slope"),
        ("mom1_slope_10", "10-bar 1m momentum slope"),
    ]

    print("Momentum Feature Statistics for APPROVED TRADES:")
    print("-" * 90)

    for feature, description in momentum_features:
        if feature not in approved.columns:
            continue

        vals = pd.to_numeric(approved[feature], errors="coerce").dropna()
        if len(vals) == 0:
            continue

        print(f"{feature:<25} {description}")
        print(f"  Mean: {vals.mean():>8.3f} | Median: {vals.median():>8.3f} | " +
              f"Neg%: {100*(vals < 0).sum()/len(vals):>5.1f}% | Pos%: {100*(vals > 0).sum()/len(vals):>5.1f}%")
        print()


def analyze_late_entry_correlation(df: pd.DataFrame):
    """Check correlation between features and actual outcomes (win/loss)."""
    print("=" * 90)
    print("FEATURE CORRELATION WITH OUTCOMES (Win vs Loss)")
    print("=" * 90)
    print()

    approved = df[df["setup_valid"] == "yes"].copy()
    winners = approved[approved["is_win"] == 1]
    losers = approved[approved["is_win"] == 0]

    print(f"Winners: {len(winners)} trades ({100*len(winners)/len(approved):.1f}%)")
    print(f"Losers:  {len(losers)} trades ({100*len(losers)/len(approved):.1f}%)")
    print()

    key_features = [
        "entry_before_rebreak",
        "first_break_seen",
        "velocity_1m_5m",
        "velocity_1m_10m",
        "mom1_slope_5",
        "pivot_retracement_pct",
        "wick_through_other_side_pct",
        "close_in_side_1m",
    ]

    print("Feature Comparison: Winners vs Losers")
    print("-" * 90)
    print(f"{'Feature':<30} {'Winners Mean':>15} {'Losers Mean':>15} {'Δ %':>10} {'WR Impact':>15}")
    print("-" * 90)

    for feature in key_features:
        if feature not in approved.columns:
            continue

        w_vals = pd.to_numeric(winners[feature], errors="coerce").dropna()
        l_vals = pd.to_numeric(losers[feature], errors="coerce").dropna()

        if len(w_vals) == 0 or len(l_vals) == 0:
            continue

        w_mean = w_vals.mean()
        l_mean = l_vals.mean()
        pct_diff = 100 * (w_mean - l_mean) / l_mean if l_mean != 0 else 0

        # Correlation coefficient
        try:
            corr = approved[feature].astype(float).corr(approved["is_win"])
        except:
            corr = 0

        print(f"{feature:<30} {w_mean:>15.3f} {l_mean:>15.3f} {pct_diff:>9.1f}% {corr:>14.3f}")

    print()


def identify_problem_trades(df: pd.DataFrame):
    """Find trades that entered too late but still got approved."""
    print("=" * 90)
    print("PROBLEM TRADES: Late entries that got approved")
    print("=" * 90)
    print()

    approved = df[df["setup_valid"] == "yes"].copy()

    # Define "late entry" as:
    # - Low velocity (momentum already exhausted)
    # - Entry after rebreak (already past first impulse)
    # - Low wick penetration (not a clean break)

    late_entries = approved[
        (approved["velocity_1m_5m"].astype(float) < 0.5) |
        (approved["entry_before_rebreak"].astype(int) == 0) |
        (approved["wick_through_other_side_pct"].astype(float) < 0.2)
    ].copy()

    print(f"Late entry trades (any of 3 conditions): {len(late_entries)} ({100*len(late_entries)/len(approved):.1f}%)")
    print()

    # Win rate on late entries
    late_wr = late_entries["is_win"].mean()
    early_wr = approved[~approved.index.isin(late_entries.index)]["is_win"].mean()

    print(f"Win rate - Late entries:  {100*late_wr:.1f}% ({late_entries['is_win'].sum()} wins / {len(late_entries)} trades)")
    print(f"Win rate - Early entries: {100*early_wr:.1f}% ({approved[~approved.index.isin(late_entries.index)]['is_win'].sum()} wins)")
    print()

    # P&L on late entries
    late_pnl = late_entries["net_pnl"].sum()
    early_pnl = approved[~approved.index.isin(late_entries.index)]["net_pnl"].sum()

    print(f"P&L - Late entries:  ${late_pnl:>8,.0f}")
    print(f"P&L - Early entries: ${early_pnl:>8,.0f}")
    print()


def main():
    print("\n" + "=" * 90)
    print("WHY ARE TRADES BEING TAKEN TOO LATE? (PRICE-RELATIVE)")
    print("=" * 90 + "\n")

    df = load_data()

    analyze_entry_price_position(df)
    analyze_momentum_features(df)
    analyze_late_entry_correlation(df)
    identify_problem_trades(df)

    print("=" * 90)
    print("SUMMARY: ROOT CAUSES OF LATE ENTRIES")
    print("=" * 90)
    print()
    print("1. MOMENTUM THRESHOLDS TOO LENIENT")
    print("   - Trades with negative velocity are being approved")
    print("   - velocity_1m_5m and velocity_1m_10m should have minimum thresholds")
    print()
    print("2. ENTRY_BEFORE_REBREAK not properly gating")
    print("   - Entries AFTER the rebreak (already past first impulse) are approved")
    print("   - Should be much stronger gate or hard constraint")
    print()
    print("3. WICK_THROUGH_OTHER_SIDE_PCT too low")
    print("   - Entries with <20% wick penetration shouldn't be approved")
    print("   - Indicates setup didn't break cleanly")
    print()
    print("4. NO HARD CONSTRAINT on maximum distance from first leg")
    print("   - Should reject trades entering >X points from first_leg_extreme")
    print()


if __name__ == "__main__":
    main()
