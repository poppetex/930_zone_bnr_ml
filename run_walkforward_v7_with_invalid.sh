#!/bin/bash

# Walk-forward OOS backtest v7: Retrained with invalid examples
# Training: jan25-jun10 (expanded with setupvalidno invalid trades)
# Testing: Jul-Dec 2025

BACKTEST_SCRIPT="/Users/radhikaarora/Documents/Trading ML/New Project/snapshots/v1_pre_scalein_2026-02-28/backtest_system_oos_ml_first.py"
TRAIN_FEATURES="/Users/radhikaarora/Documents/Trading ML/New Project/output/v0_930_features.csv"
BARS_30S="/Users/radhikaarora/Documents/Trading ML/Input Data/market/mnq_30s.csv"
BARS_1M="/Users/radhikaarora/Documents/Trading ML/Input Data/market/mnq_1m.csv"
OUT_DIR="/Users/radhikaarora/Documents/Trading ML/New Project/output/walkforward_v7_with_invalid"

mkdir -p "$OUT_DIR"

echo "Running walk-forward backtest V7"
echo "Training: jan25-jun10 + setupvalidno invalid trades (184 total: 118 valid, 66 invalid)"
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
        2>&1 | grep -E "(trades|P&L|win|Wrote)" | tail -5
done

echo ""
echo "✓ Walk-forward backtest v7 complete"
echo "Results saved to: $OUT_DIR"
