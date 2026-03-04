# V7++ (V7+ with jan24.csv) vs V7+ Comparison

## Test Period: December 2025 - February 2026

### Training Data Composition

**V7+ (Baseline):**
- Total trades: 224
  - Valid: 118 (from normalized_trades_with_invalid_v7.csv)
  - Invalid: 77 (from normalized_trades_with_invalid_v7.csv)
  - Historical: 29 (nov24.csv)

**V7++ (New - with jan24.csv):**
- Total trades: 269 (+45 trades)
  - Valid: 158
  - Invalid: 111
  - Historical: 29 (nov24.csv) + 45 (jan24.csv)

---

## December 2025 Results

### V7++ (with jan24.csv)
- **Trades:** 46
- **Total P&L:** +$558.50
- **Avg P&L:** +$12.14 per trade
- **Win Rate:** 56.5%
- **Max Win:** +$212.00
- **Max Loss:** -$156.00

### V7+ Baseline
- **Trades:** 46
- **Total P&L:** +$1,237.00
- **Avg P&L:** +$26.89 per trade
- **Win Rate:** 65.2%
- **Max Win:** +$205.00
- **Max Loss:** -$235.00

### December Comparison
- **P&L Change:** -$678.50 (-54.9% worse)
- **Win Rate Change:** -8.7 percentage points
- **Average Trade Quality:** Degraded significantly

---

## January 2026 Results

### V7++ (with jan24.csv)
- **Trades:** 32
- **Total P&L:** -$142.50
- **Avg P&L:** -$4.45 per trade
- **Win Rate:** 50.0%
- **Max Win:** +$193.00
- **Max Loss:** -$168.00

### V7+ Baseline
- **Trades:** 31
- **Total P&L:** -$167.00
- **Avg P&L:** -$5.39 per trade
- **Win Rate:** 45.2%
- **Max Win:** +$169.00
- **Max Loss:** -$165.00

### January Comparison
- **P&L Change:** +$24.50 (+14.7% better)
- **Win Rate Change:** +4.8 percentage points
- **Trades:** +1 additional trade

---

## February 2026 Results

### V7++ (with jan24.csv)
- **Trades:** 32
- **Total P&L:** +$2,832.50
- **Avg P&L:** +$88.52 per trade
- **Win Rate:** 65.6%
- **Max Win:** +$719.00
- **Max Loss:** -$205.00

### V7+ Baseline
- **Trades:** 35
- **Total P&L:** +$2,716.00
- **Avg P&L:** +$77.60 per trade
- **Win Rate:** 62.9%
- **Max Win:** +$704.00
- **Max Loss:** -$260.00

### February Comparison
- **P&L Change:** +$116.50 (+4.3% better)
- **Win Rate Change:** +2.7 percentage points
- **Trades:** -3 fewer trades
- **Better average trade quality** but slightly fewer entries

---

## Combined Results (Dec 2025 - Feb 2026)

### V7++ Totals
- **Total Trades:** 110
- **Total P&L:** +$3,248.50
- **Combined Win Rate:** 57.4%
- **Avg P&L per Trade:** +$29.53

### V7+ Baseline Totals
- **Total Trades:** 112
- **Total P&L:** +$3,786.00
- **Combined Win Rate:** 57.8%
- **Avg P&L per Trade:** +$33.80

### Overall Comparison
- **P&L Change:** -$537.50 (-14.2% worse)
- **Trade Difference:** -2 fewer trades
- **Win Rate Change:** -0.4 percentage points
- **Average Trade Quality:** Degraded by $4.27 per trade

---

## Analysis & Conclusion

### Summary
Adding jan24.csv to the V7+ training data (creating V7++) resulted in **DEGRADED performance** on the Dec 2025 - Feb 2026 period:

- **Overall Impact:** -$537.50 loss (-14.2% degradation)
- **Worst Month:** December 2025 (-$678.50 loss, -54.9% worse)
- **Best Impact:** February 2026 (+$116.50 gain, +4.3% better)
- **Neutral:** January 2026 (+$24.50 gain, +14.7% better, but still negative months)

### Pattern Observation
This mirrors the **mayjun.csv degradation** from earlier testing:
- mayjun.csv (May-June 2024 data) degraded Jul-Oct 2025 performance
- jan24.csv (January 2024 data) degrades Dec 2025 - Feb 2026 performance

### Interpretation
Historical data from seasonal periods (Jan 2024 for Dec-Feb testing) appears to introduce noise or seasonal patterns that don't generalize well to recent market conditions. The temporal gap (~2 years) between January 2024 training data and December 2025-February 2026 test data may be too large for effective feature transfer.

### Recommendation
**REJECT jan24.csv addition.** Stick with V7+ (224 trades) as the production model:
- V7+ demonstrated +$2,900 improvement (+49.5%) across 8 months (Jul 2025 - Feb 2026)
- V7+ was already approved for production
- Adding older seasonal data (jan24.csv) degrades performance by 14.2% on the test period
- Similar to mayjun.csv rejection due to degradation

---

## Files Generated
- Training: `normalized_trades_v7_plus_nov24_jan24.csv` (269 trades)
- Features: `output/v7_plus_nov24_jan24/v0_930_features.csv`
- Backtests: `output/oos_xgb_v7plus_jan24/oos_*_report_ml_first.json`
