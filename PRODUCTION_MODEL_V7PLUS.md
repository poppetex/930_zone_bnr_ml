# Production Model: V7+ (Final)

**Status:** ✅ APPROVED FOR PRODUCTION
**Effective Date:** March 3, 2026
**Performance:** +$2,900 (+49.5%) over V7 across 8-month period (Jul 2025 - Feb 2026)

## Model Configuration

### Training Data
- **File:** `normalized_trades_v7_plus_nov24.csv`
- **Total Trades:** 224 (195 original V7 + 29 Nov 2024)
- **Composition:**
  - 118 valid trades
  - 77 invalid trades (with proper labeling)
  - 29 November 2024 historical trades

### Feature Matrix
- **File:** `output/v7_plus_nov24/v0_930_features.csv`
- **Features:** 39 engineered features from market data
- **Build Command:**
```bash
python3 build_v0_930_dataset.py \
  --labeled-csv normalized_trades_v7_plus_nov24.csv \
  --bars-30s /path/to/mnq_30s.csv \
  --bars-1m /path/to/mnq_1m.csv \
  --out-dir output/v7_plus_nov24
```

### Backtest Configuration
**Optimal Settings:**
- Model: XGBoost (backtest_system_oos_xgb.py)
- Max trades per day: 3
- Force exit time: 10:35:00 EST
- Entry window: 09:35-10:30 EST
- Minimum spacing: 4.0 minutes

## Performance Metrics (8 Months: Jul 2025 - Feb 2026)

| Metric | V7 | V7+ | Improvement |
|--------|-----|-----|------------|
| Total Trades | 302 | 353 | +51 |
| Total PnL | +$5,855.00 | +$8,755.00 | +$2,900.00 |
| Avg per Trade | +$19.37 | +$24.79 | +$5.42 |
| Win Rate | — | ~54% | — |
| Win/Loss Ratio | — | ~1.72 | — |
| Max Drawdown | — | -$796 | — |

## Monthly Breakdown

| Month | PnL | Trades | Win Rate |
|-------|-----|--------|----------|
| Jul 2025 | +$1,068.00 | 56 | 62.5% |
| Aug 2025 | +$1,064.50 | 46 | 60.9% |
| Sep 2025 | +$811.00 | 54 | 57.4% |
| Oct 2025 | -$191.00 | 46 | 47.8% |
| Nov 2025 | +$2,216.50 | 44 | 56.8% |
| Dec 2025 | +$1,237.00 | 46 | 65.2% |
| Jan 2026 | -$167.00 | 31 | 45.2% |
| Feb 2026 | +$2,716.00 | 35 | 62.9% |
| **TOTAL** | **+$8,755.00** | **353** | **~54.1%** |

## Implementation

### To Run V7+ Backtest:
```bash
cd /Users/radhikaarora/Documents/Trading\ ML/New\ Project

python3 backtest_system_oos_xgb.py \
  --train-features output/v7_plus_nov24/v0_930_features.csv \
  --bars-30s /path/to/mnq_30s.csv \
  --bars-1m /path/to/mnq_1m.csv \
  --test-month YYYY-MM \
  --max-trades-per-day 3 \
  --force-exit 10:35:00 \
  --out-dir output/v7_plus_[experiment]
```

### Files to Keep
- ✅ `normalized_trades_v7_plus_nov24.csv` - Training data
- ✅ `output/v7_plus_nov24/v0_930_features.csv` - Feature matrix
- ✅ `backtest_system_oos_xgb.py` - Backtest engine
- ✅ `build_v0_930_dataset.py` - Feature builder

### Deprecated Models
- ❌ V7 (195 trades) - Replaced by V7+
- ❌ V0 - V6 - Superseded

## Key Success Factors

1. **Nov 2024 Data Addition**: Historical data helps model learn seasonal patterns
2. **Invalid Trade Labeling**: Proper "entry_too_late" labels help model avoid overextended entries
3. **XGBoost Architecture**: 4 specialized models (validity, direction, win, pnl)
4. **Consistent Exit Time**: 10:35 ET exit window is optimal
5. **Max Trades Limit**: 3 trades/day is sweet spot

## Forward Deployment

This model is ready for:
- ✅ Live trading validation (paper trading first)
- ✅ Monthly performance monitoring
- ✅ Periodic retraining with new data
- ✅ Risk management implementation (max drawdown controls)

---
**Last Updated:** 2026-03-03
**Approved By:** User
**Performance vs Baseline:** +49.5% (8-month period)
