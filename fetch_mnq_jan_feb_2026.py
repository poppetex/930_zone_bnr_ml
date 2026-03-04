#!/usr/bin/env python3
"""Fetch Databento OHLCV data for MNQ – January + February 2026, 9:30–11:00 AM ET.

Fetches only the 9:30–11:00 AM ET window per day directly in the API call.
Produces CSV files with 1-minute and 30-second bars.

Requirements:
  pip install databento pandas pyarrow exchange-calendars

Set your API key via:
  export DATABENTO_API_KEY="db-XXXX"
"""

from __future__ import annotations

import os
from datetime import date, datetime, time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import databento as db
import exchange_calendars as xcals
import pandas as pd

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DATASET  = "GLBX.MDP3"   # CME Globex MDP3
SYMBOL   = "MNQ.c.0"     # front-month continuous contract
STYPE_IN = "continuous"

ET = ZoneInfo("America/New_York")

SESSION_START = dtime(9, 30)
SESSION_END   = dtime(11, 0)   # exclusive (stops at 11:00 AM)

OUT_DIR = Path("/Users/radhikaarora/Documents/Trading ML/Input Data/market")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def trading_days_2026() -> list[date]:
    """Get all trading days in Jan + Feb 2026."""
    cal = xcals.get_calendar("XNYS")
    # Jan 1 - Feb 28, 2026
    sessions = cal.sessions_in_range("2026-01-01", "2026-02-28")
    return [s.date() for s in sessions]


def fetch_per_day(client: db.Historical, schema: str, days: list[date]) -> pd.DataFrame:
    """Issue one API request per trading day, each scoped to 9:30–11:00 AM ET."""
    frames: list[pd.DataFrame] = []
    
    for i, day in enumerate(days, 1):
        start_et = datetime.combine(day, SESSION_START, tzinfo=ET)
        end_et   = datetime.combine(day, SESSION_END,   tzinfo=ET)
        
        print(f"[{i:2d}/{len(days)}] {day}  [{start_et.strftime('%H:%M')}–{end_et.strftime('%H:%M')} ET]", end="  ")
        
        try:
            data = client.timeseries.get_range(
                dataset=DATASET,
                symbols=[SYMBOL],
                schema=schema,
                start=start_et,
                end=end_et,
                stype_in=STYPE_IN,
            )
            df = data.to_df()
            print(f"{len(df):>4} rows")
            
            if not df.empty:
                frames.append(df)
        except Exception as e:
            print(f"ERROR: {e}")
    
    if not frames:
        print("No data retrieved!")
        return pd.DataFrame()
    
    combined = pd.concat(frames).sort_index()
    combined.index = combined.index.tz_convert("America/New_York")
    return combined


def resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Resample OHLCV data to specified frequency."""
    agg = {k: v for k, v in {
        "open":   "first",
        "high":   "max",
        "low":    "min",
        "close":  "last",
        "volume": "sum",
    }.items() if k in df.columns}
    return df.resample(rule, label="left", closed="left").agg(agg).dropna(subset=["open"])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # Check API key
    api_key = os.environ.get("DATABENTO_API_KEY")
    if not api_key:
        raise RuntimeError("DATABENTO_API_KEY not set. Run: export DATABENTO_API_KEY='db-XXXX'")
    
    print("=" * 80)
    print("FETCHING MNQ DATA: Jan + Feb 2026, 9:30–11:00 AM ET")
    print("=" * 80)
    print()
    
    client = db.Historical(key=api_key)
    days = trading_days_2026()
    
    print(f"Trading days to fetch: {len(days)}")
    print()
    
    # Fetch 1-minute bars
    print("Fetching 1-minute bars...")
    df_1m = fetch_per_day(client, "ohlcv-1m", days)
    print(f"Total 1m rows: {len(df_1m)}")
    print()
    
    # Fetch 1-second bars (will resample to 30s)
    print("Fetching 1-second bars (for 30s resampling)...")
    df_1s = fetch_per_day(client, "ohlcv-1s", days)
    print(f"Total 1s rows: {len(df_1s)}")
    print()
    
    # Resample 1s to 30s
    print("Resampling 1-second bars to 30-second...")
    df_30s = resample_ohlcv(df_1s, "30s")
    print(f"Total 30s rows: {len(df_30s)}")
    print()
    
    # Save to CSV
    print("Saving to CSV...")
    
    # Reset index and format
    df_1m_out = df_1m.reset_index()
    df_1m_out['timestamp'] = df_1m_out['ts_event'].dt.tz_convert('UTC')
    df_1m_out = df_1m_out[['timestamp', 'open', 'high', 'low', 'close', 'volume']]
    df_1m_out.to_csv(OUT_DIR / "mnq_1m_jan_feb_2026.csv", index=False)
    print(f"  ✅ {OUT_DIR / 'mnq_1m_jan_feb_2026.csv'}")
    
    df_30s_out = df_30s.reset_index()
    df_30s_out['timestamp'] = df_30s_out['ts_event'].dt.tz_convert('UTC')
    df_30s_out = df_30s_out[['timestamp', 'open', 'high', 'low', 'close', 'volume']]
    df_30s_out.to_csv(OUT_DIR / "mnq_30s_jan_feb_2026.csv", index=False)
    print(f"  ✅ {OUT_DIR / 'mnq_30s_jan_feb_2026.csv'}")
    
    print()
    print("=" * 80)
    print("COMPLETE!")
    print("=" * 80)


if __name__ == "__main__":
    main()
