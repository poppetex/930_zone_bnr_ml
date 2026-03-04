# Pivot Stop Calculation - How It Works & Where It Goes Wrong

## The _first_leg_pivot Function Logic

### Step 1: Find First Break of Zone
```python
if side == "long":
    br = intra["high"] >= zone_hi + tick
bidx = int(np.argmax(br.values))  # First bar where this is true
```

**What it does:** Finds the FIRST 1-minute bar where price breaks above zone_hi
**Example:** Zone is 25000, first break at bar where high = 25000.25

---

### Step 2: Calculate First Leg Extension
```python
pb = after["close"] <= zone_hi + (2 * tick)  # Looking for pullback back into zone
first_leg_ext = float(after.iloc[: max(1, int(np.argmax(pb.values)) + 1)]["high"].max())
```

**What it does:**
- Looks for when close pulls back into zone (close ≤ zone_hi)
- Takes all bars from first break UP TO pullback point
- Measures highest high in that period = first leg extension

**Example:**
- 9:35:00 - Break zone at 25000
- 9:35:30 - Close pulls back into zone at 24999
- First leg extension = highest high between 9:35-9:35:30 = maybe 25050

---

### Step 3: Define Pullback Period ⚠️ **PROBLEM HERE**
```python
pullback = after.iloc[int(np.argmax(pb.values)) :] if pb.any() else after
```

**What it does:**
- Starts from the bar where close first pulled back into zone
- Extends FROM THAT POINT UNTIL CURRENT TIME (the entry time)

**THE ISSUE:**
- If entry happens at 9:45, pullback period is 9:35:30 → 9:45 (10 minutes!)
- The pivot becomes the lowest low in that entire 10-minute period
- This can be 100+ points away from entry

**Example of Problem:**
```
9:35:00 - Break zone at 25000
9:35:30 - Pull back to 24999 (PULLBACK PERIOD STARTS HERE)
9:36:00 - Makes lower low at 24950 (normal consolidation)
9:37:00 - Makes even lower low at 24900 (wider consolidation)
9:40:00 - Makes lower low at 24800 (now very far!)
9:45:00 - Entry triggered
         ↓
Pivot = lowest low in entire 9:35:30-9:45:00 period = 24800
Stop distance = 25000 - 24800 = 200 points! ⚠️
```

---

### Step 4: Set Pivot as Extreme of Pullback
```python
pivot = float(pullback["low"].min())  # LOWEST point in pullback period
```

**What it does:** Takes the absolute lowest low point in the entire pullback period

**The Problem:**
- Pullback period is very long (multiple minutes)
- Pivot captures the deepest pull of the entire consolidation
- Not the immediate structure stop, but the worst-case scenario low

---

## Why This Definition Is Problematic

### Issue 1: Pullback Period Too Long
```
Structure should be:
9:35:00 - Break
9:35:30 - Pullback
9:36:00 - Next extension
9:45:00 - Entry (triggered by different logic)

But pivot calculation uses:
9:35:30 - 9:45:00 as pullback period (entire 10 minutes!)
Captures all the consolidation noise between real waves
```

### Issue 2: Captures Consolidation, Not Structure
The pivot should protect against reversals of the initial breakout structure, not every wiggle during consolidation:

```
What we want:
Entry → Consolidation → Next push up
Stop should be at: Local low of that first consolidation

What we get:
Entry → Many waves of consolidation → Lowest point during ALL consolidation
Stop is at: Lowest point of everything, even later waves
```

### Issue 3: Entry Timing Creates Arbitrarily Large Stops
```
If entry at 9:40 → stop might be 25 points away
If entry at 9:50 → stop might be 75 points away
Same trade structure, different stop distances just because entry triggered later
```

---

## Why It Goes Wrong in Your Data

From analysis:
- 21 trades with 50-100 point stops
- Max stop: 129.50 points away
- These represent trades where consolidation extended very far in time
- By the time entry triggered, the pullback pivot was 100+ points deep

**Example from your data:**
```
2026-02-13 SHORT entry at 24672.75
Stop hit at 24802.25 (129.50 points away!)
Loss: -$259.00

Likely scenario:
- Initial short break
- Pull back into zone
- Extended consolidation from 9:35-9:45
- Multiple waves down and back up during consolidation
- Pivot = lowest point during that whole period (24802)
- Entry triggered at 9:45
- Stop placed 129 points away for a trade with maybe 5-10 point real structure
```

---

## What the Pivot Should Be

**Option A: First Pullback Bar Only**
```python
# Use only the FIRST pullback bar, not the entire consolidation
first_pullback_idx = int(np.argmax(pb.values))
pivot = pullback.iloc[first_pullback_idx]["low"]  # Just that bar, not min of all
```
This captures the initial structure protection without consolidation noise.

**Option B: Limited Pullback Period (e.g., 3 bars)**
```python
# Only look at first 3 bars of pullback period
limited_pullback = pullback.iloc[:3]  # First 3 bars only
pivot = limited_pullback["low"].min()
```
Captures some pullback movement but not extended consolidation.

**Option C: Use Entry Price with Offset**
```python
# Simple: stop is fixed distance from entry based on first leg size
stop_distance = first_leg_ext - zone_hi  # How far the initial break was
pivot = entry_price - (0.3 * stop_distance)  # Stop at 30% of initial move
```
More deterministic, less market structure dependent.

**Option D: Use Pullback Retracement Limit**
```python
# If pullback exceeds 50% of first leg, cap it
max_retr_allowed = 0.5
max_pullback_level = first_leg_ext - (max_retr_allowed * leg_span)
pivot = max(pullback["low"].min(), max_pullback_level)  # Use tighter of the two
```
Balances structure with stop placement limits.

---

## Recommendation

The core problem is: **The pullback period extends too long in time.**

When should the pullback period end?
- Option: End at entry time (current) → captures extended consolidation ← problem
- Option: End at first pullback close + 2-3 bars → captures initial structure ✓
- Option: End when price rebreaks first leg → captures initial pullback only ✓

What's your intuition? Should the pivot be based on:
1. Just the immediate pullback structure (first 1-2 bars)?
2. Limited lookback (first 3-5 bars of pullback)?
3. Entry price ± fixed offset?
4. Something else from your trading experience?

