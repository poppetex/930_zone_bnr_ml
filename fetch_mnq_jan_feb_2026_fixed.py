#!/usr/bin/env python3
"""Fetch Databento OHLCV data for MNQ – January + February 2026, 9:30–11:00 AM ET.

Produces CSV files with 1-minute and 30-second bars (resampled from 1m).
"""

from __future__ import annotations

import os
import sys
from datetime import date, datetime, time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import databento as db
import exchange_calendars as xcals
import pandas as pd

# Config
DATASET = "GLBX.MDP3"
SYMBOL = "MNQ.c.0"
STYPE_IN = "continuous"
ET = ZoneInfo("America/New_York")
SESSION_START = dtime(9, 30)
SESSION_END = dtime(11, 0)

OUT_DIR = Path("/Users/radhikaarora/Documents/Trading ML/Input Data/market")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def trading_days_2026() -> list[date]:
    """Get all trading days in Jan + Feb 2026."""
    cal = xcals.get_calendar("XNYS")
    sessions = cal.sessions_in_range("2026-01-01", "2026-02-28")
    return [s.date() for s in sessions]

def main():
    api_key = os.environ.get("DATABENTO_API_KEY")
    if not api_key:
        raise RuntimeError("DATABENTO_API_KEY not set")

    print("=" * 80, flush=True)
    print("FETCHING MNQ DATA: Jan + Feb 2026, 9:30–11:00 AM ET", flush=True)
    print("=" * 80, flush=True)
    print(flush=True)

    client = db.Historical(key=api_key)
    days = trading_days_2026()

    print(f"Trading days to fetch: {len(days)}", flush=True)
    print(flush=True)

    # Fetch 1-minute bars
    print("Fetching 1-minute bars...", flush=True)
    frames_1m = []

    for i, day in enumerate(days, 1):
        start_et = datetime.combine(day, SESSION_START, tzinfo=ET)
        end_et = datetime.combine(day, SESSION_END, tzinfo=ET)

        print(f"[{i:2d}/{len(days)}] {day}", end="  ", flush=True)

        try:
            data = client.timeseries.get_range(
                dataset=DATASET,
                symbols=[SYMBOL],
                schema="ohlcv-1m",
                start=start_et,
                end=end_et,
                stype_in=STYPE_IN,
            )
            df = data.to_df()
            print(f"{len(df):>4} rows", flush=True)

            if not df.empty:
                frames_1m.append(df)
        except Exception as e:
            print(f"ERROR: {e}", flush=True)

    # Combine 1-minute data
    if not frames_1m:
        print("No data retrieved!", flush=True)
        return

    df_1m = pd.concat(frames_1m).sort_index()
    df_1m.index = df_1m.index.tz_convert("America/New_York")

    print(f"\nTotal 1m rows: {len(df_1m)}", flush=True)
    print(flush=True)

    # Resample 1m to 30s
    print("Resampling 1-minute bars to 30-second...", flush=True)
    agg_dict = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }
    df_30s = df_1m.resample("30s", label="left", closed="left").agg(agg_dict).dropna(subset=["open"])
    print(f"Total 30s rows: {len(df_30s)}", flush=True)
    print(flush=True)

    # Save to CSV
    print("Saving to CSV...", flush=True)

    # Format 1m
    df_1m_out = df_1m.reset_index()
    df_1m_out['timestamp'] = df_1m_out['ts_event'].dt.tz_convert('UTC')
    df_1m_out = df_1m_out[['timestamp', 'open', 'high', 'low', 'close', 'volume']]
    csv_1m = OUT_DIR / "mnq_1m_jan_feb_2026.csv"
    df_1m_out.to_csv(csv_1m, index=False)
    print(f"  ✅ {csv_1m}", flush=True)

    # Format 30s
    df_30s_out = df_30s.reset_index()
    df_30s_out['timestamp'] = df_30s_out['ts_event'].dt.tz_convert('UTC')
    df_30s_out = df_30s_out[['timestamp', 'open', 'high', 'low', 'close', 'volume']]
    csv_30s = OUT_DIR / "mnq_30s_jan_feb_2026.csv"
    df_30s_out.to_csv(csv_30s, index=False)
    print(f"  ✅ {csv_30s}", flush=True)

    print(flush=True)
    print("=" * 80, flush=True)
    print("COMPLETE!", flush=True)
    print("=" * 80, flush=True)

if __name__ == "__main__":
    main()
