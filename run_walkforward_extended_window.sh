#!/bin/bash

# Walk-forward OOS backtest with extended entry window
# Training: jan25-jun10 (v5 with day_bnr_fail removed)
# Entry: 09:30-11:00 (extended from 10:30)
# Exit: 15:30 (end of regular session, no hard exit)

BACKTEST_SCRIPT="/Users/radhikaarora/Documents/Trading ML/New Project/snapshots/v1_pre_scalein_2026-02-28/backtest_system_oos_ml_first.py"
TRAIN_FEATURES="/Users/radhikaarora/Documents/Trading ML/New Project/output/v0_930_features.csv"
BARS_30S="/Users/radhikaarora/Documents/Trading ML/Input Data/market/mnq_30s.csv"
BARS_1M="/Users/radhikaarora/Documents/Trading ML/Input Data/market/mnq_1m.csv"
OUT_DIR="/Users/radhikaarora/Documents/Trading ML/New Project/output/walkforward_v6_extended_window"

mkdir -p "$OUT_DIR"

echo "Running walk-forward backtest with extended entry window"
echo "Training: jan25-jun10 (no day_bnr_fail)"
echo "Entry Window: 09:30-11:00 (extended from 10:30)"
echo "Force Exit: 15:30 (end of session, no mid-session hard exit)"
echo "Testing: Jul-Dec 2025"
echo ""

for month in 2025-07 2025-08 2025-09 2025-10 2025-11 2025-12; do
    echo "Testing $month..."
    python3 "$BACKTEST_SCRIPT" \
        --train-features "$TRAIN_FEATURES" \
        --bars-30s "$BARS_30S" \
        --bars-1m "$BARS_1M" \
        --test-month "$month" \
        --out-dir "$OUT_DIR" \
        --entry-end "11:00:00" \
        --force-exit "15:30:00" \
        2>&1 | grep -E "(trades|P&L|win|Wrote)" | tail -5
done

echo ""
echo "✓ Walk-forward backtest complete"
echo "Results saved to: $OUT_DIR"
