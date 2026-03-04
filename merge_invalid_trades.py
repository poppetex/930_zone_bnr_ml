#!/usr/bin/env python3
"""Merge setupvalidno.csv with normalized_trades.csv for v7 retraining.

Adds negative examples (invalid trades) to the training set so the model learns
what NOT to approve: high momentum but late entry, or insufficient structure.
"""

from __future__ import annotations

import os
import re

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def normalize_invalid_reason(raw: object) -> object:
    """Parse raw free-text Invalid Reason into deduplicated canonical tags.

    Uses same logic as normalize_trades.py
    """
    if not isinstance(raw, str) or not raw.strip():
        return np.nan

    # Phrase matchers (same as normalize_trades.py + new ones)
    PHRASE_MATCHERS = [
        ("poor pivot quality", "poor_pivot_quality"),
        ("not enough bnr structure", "insufficient_bnr_structure"),
        ("bnr structure", "insufficient_bnr_structure"),
        ("not enough confirmation strength", "insufficient_strength"),
        ("insufficient strength", "insufficient_strength"),
        ("entry too late", "entry_too_late"),
        ("pivot did not touch 930 zone", "pivot_missed_zone"),
        ("did not touch 930", "pivot_missed_zone"),
        ("structure", "insufficient_bnr_structure"),
    ]

    TAG_ORDER = [
        "insufficient_bnr_structure",
        "poor_pivot_quality",
        "insufficient_strength",
        "entry_too_late",
        "pivot_missed_zone",
    ]

    text = raw.strip().lower()
    parts = [p.strip() for p in text.split(",") if p.strip()]

    tags = set()
    for part in parts:
        part = re.sub(r"^and\s+", "", part).strip()
        if not part:
            continue
        matched = False
        for phrase, canonical in PHRASE_MATCHERS:
            if phrase in part:
                tags.add(canonical)
                matched = True
                break
        if not matched:
            fallback = re.sub(r"[^a-z0-9]+", "_", part).strip("_")
            if fallback:
                tags.add(fallback)

    if not tags:
        return np.nan

    ordered = [t for t in TAG_ORDER if t in tags] + sorted(tags - set(TAG_ORDER))
    return ",".join(ordered)


def main():
    print("=" * 90)
    print("MERGING INVALID TRADES FOR V7 RETRAINING")
    print("=" * 90)
    print()

    # Load setupvalidno.csv (invalid trades)
    invalid_path = "/Users/radhikaarora/Documents/Trading ML/Input Data/setupvalidno.csv"
    invalid_trades = pd.read_csv(invalid_path)

    print(f"Loaded setupvalidno.csv: {len(invalid_trades)} invalid trades")
    print()

    # Standardize column names to match normalized_trades.csv
    column_mapping = {
        "Open Date": "Open Date",
        "Open Time": "Open Time",
        "Close Time": "Close Time",
        "Duration": "Duration",
        "Net P&L": "Net P&L",
        "Side": "Side",
        "Price MFE": "Price MFE",
        "Price MAE": "Price MAE",
        "Position MFE": "Position MFE",
        "Position MAE": "Position MAE",
        "Executions": "Executions",
        "Setup Valid": "Setup Valid",
        "Entry Price": "Entry Price",
        "Exit Price": "Exit Price",
        "Entry Phase": "Entry Phase",
        "Chop Context": "Chop Context",
        "Setup Type": "Setup Type",
        "Structure Grade": "Structure Grade",
        "Strength Grade": "Strength Grade",
        "Pivot Quality": "Pivot Hold Quality",
        "Invalid Reason": "Invalid Reason",
    }

    # Normalize Invalid Reason
    invalid_trades["Invalid Reason"] = invalid_trades["Invalid Reason"].apply(
        normalize_invalid_reason
    )

    print("Normalized Invalid Reason tags:")
    print(invalid_trades["Invalid Reason"].value_counts())
    print()

    # Load current normalized_trades.csv
    normalized_path = os.path.join(BASE_DIR, "normalized_trades.csv")
    valid_trades = pd.read_csv(normalized_path)

    print(f"Loaded normalized_trades.csv: {len(valid_trades)} valid trades")
    print()

    # Select only columns that exist in both
    common_cols = [col for col in valid_trades.columns if col in invalid_trades.columns]
    print(f"Common columns: {len(common_cols)}")

    valid_trades_subset = valid_trades[common_cols].copy()
    invalid_trades_subset = invalid_trades[common_cols].copy()

    # Ensure Setup Valid column is correct
    print(f"\nSetup Valid distribution in valid_trades: {valid_trades_subset['Setup Valid'].value_counts().to_dict()}")
    print(f"Setup Valid distribution in invalid_trades: {invalid_trades_subset['Setup Valid'].value_counts().to_dict()}")

    # Merge them
    merged = pd.concat([valid_trades_subset, invalid_trades_subset], ignore_index=True)

    print()
    print("=" * 90)
    print("MERGED DATASET STATS")
    print("=" * 90)
    print(f"Total trades: {len(merged)}")
    print(f"  Valid (yes):   {(merged['Setup Valid'] == 'yes').sum()}")
    print(f"  Invalid (no):  {(merged['Setup Valid'] == 'no').sum()}")
    print()

    # Show Invalid Reason distribution
    print("Invalid Reason distribution (in invalid trades):")
    invalid_reasons = merged[merged["Setup Valid"] == "no"]["Invalid Reason"].dropna()
    all_tags = []
    for reasons_str in invalid_reasons:
        for tag in str(reasons_str).split(","):
            all_tags.append(tag.strip())

    from collections import Counter
    tag_counts = Counter(all_tags)
    for tag, count in tag_counts.most_common():
        print(f"  {tag:<40} {count:>3}")

    print()

    # Save merged dataset
    output_path = os.path.join(BASE_DIR, "normalized_trades_with_invalid_v7.csv")
    merged.to_csv(output_path, index=False)

    print(f"✓ Saved merged dataset to: {output_path}")
    print()
    print("Next steps:")
    print("  1. Use normalized_trades_with_invalid_v7.csv as input to build_v0_930_dataset.py")
    print("  2. Retrain models with both valid and invalid examples")
    print("  3. Run walk-forward backtest as v7")
    print("  4. Compare v7 results vs v5")


if __name__ == "__main__":
    main()
