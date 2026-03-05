#!/usr/bin/env python3
"""
Step 3: Real-Time Streaming  +  V7+ XGBoost Trading Engine

Delivers two bar series for /MNQ:
  - 1m  bars  →  CHART_FUTURES service   (native, arrives on bar close)
  - 30s bars  →  LEVELONE_FUTURES ticks, aggregated client-side

Both bar series are forwarded to TradingEngine (live_trader.py), which
evaluates entry/exit signals using the V7+ XGBoost model and logs
hypothetical trades to output/live/live_trades_YYYY-MM-DD.csv.

Run with:   python3 stream_test.py
            python3 stream_test.py --no-engine    ← raw bars only, no signals
"""

import argparse
import json
import asyncio
import ssl
import time
from pathlib import Path
from datetime import datetime

import certifi
import httpx
import websockets

from token_manager import get_valid_access_token


# ─────────────────────────────────────────────────────────────────────────────
# 30-second bar aggregator
# ─────────────────────────────────────────────────────────────────────────────

class Bar30s:
    """
    Accumulates LEVELONE_FUTURES ticks into 30-second OHLCV bars.

    LEVELONE_FUTURES delivers continuous quote updates.  We bucket them by
    30-second wall-clock windows and emit a completed bar each time the
    window rolls over.

    Uses a 150ms emit delay to allow late-arriving ticks to be included
    before closing and emitting the bar. This fixes issues where ticks from
    the end of a period arrive after the boundary.

    Volume = change in field 8 (cumulative day volume) across the window,
    so each bar reflects true transacted volume.
    """

    def __init__(self, emit_delay_sec: float = 0.150):
        self._win_ms = None   # epoch-ms of current window start
        self._open   = None
        self._high   = None
        self._low    = None
        self._close  = None
        self._vol0   = None   # day-volume at window open
        self._vol    = 0      # volume accumulated this window
        self._sym    = '/MNQ'

        self._pending_bar = None      # completed bar waiting to emit
        self._pending_time = None     # when bar was completed (epoch seconds)
        self._emit_delay_sec = emit_delay_sec  # buffer time for late ticks

    @staticmethod
    def _floor30(ms: int) -> int:
        """Floor epoch-ms to the nearest 30-second boundary."""
        return (ms // 30_000) * 30_000

    def update(self, symbol: str, last: float,
               total_vol: int, trade_time_ms: int):
        """
        Ingest one tick.  Returns a completed bar dict when one is ready to
        emit (after delay), otherwise returns None.

        Bar dict keys: symbol, time_ms, open, high, low, close, volume
        """
        now = time.time()

        # Check if pending bar is ready to emit (delay has passed)
        emit_this = None
        if self._pending_bar and (now - self._pending_time) > self._emit_delay_sec:
            emit_this = self._pending_bar
            self._pending_bar = None
            self._pending_time = None

        win = self._floor30(trade_time_ms)
        self._sym = symbol

        # ── first tick ever ──
        if self._win_ms is None:
            self._win_ms = win
            self._open = self._high = self._low = self._close = last
            self._vol0 = total_vol
            return emit_this

        # ── same 30s window: accumulate this tick ──
        if win == self._win_ms:
            if last > self._high: self._high = last
            if last < self._low:  self._low  = last
            self._close = last
            self._vol   = max(0, total_vol - self._vol0)
            return emit_this

        # ── new window detected: mark current as pending ──
        self._pending_bar = {
            'symbol':  self._sym,
            'time_ms': self._win_ms,
            'open':    self._open,
            'high':    self._high,
            'low':     self._low,
            'close':   self._close,
            'volume':  self._vol,
        }
        self._pending_time = now

        # Reset for new window
        self._win_ms = win
        self._open = self._high = self._low = self._close = last
        self._vol0 = total_vol
        self._vol  = 0

        return emit_this


# ─────────────────────────────────────────────────────────────────────────────
# print helpers
# ─────────────────────────────────────────────────────────────────────────────

def _fmt(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000).strftime('%Y-%m-%d %H:%M:%S')


def _print_1m(bar: dict) -> None:
    ts  = bar.get('1')
    sym = bar.get('key', '/MNQ')
    o, h, l, c, v = (bar.get(k) for k in ('2', '3', '4', '5', '6'))
    print(f"  1m  {_fmt(ts)} | {sym} | "
          f"O:{o:.2f} H:{h:.2f} L:{l:.2f} C:{c:.2f} V:{int(v)}")


def _print_30s(bar: dict) -> None:
    print(f" 30s  {_fmt(bar['time_ms'])} | {bar['symbol']} | "
          f"O:{bar['open']:.2f} H:{bar['high']:.2f} "
          f"L:{bar['low']:.2f} C:{bar['close']:.2f} V:{bar['volume']}")


# ─────────────────────────────────────────────────────────────────────────────
# main
# ─────────────────────────────────────────────────────────────────────────────

async def stream_mnq(engine=None):
    """Connect to Schwab Streamer and emit both 1m and 30s MNQ bars.

    engine: TradingEngine instance, or None for raw-bar-only mode.
    """

    if not Path("token.json").exists():
        print("ERROR: token.json not found — run schwab_auth_direct.py first")
        return False

    print("=" * 70)
    print("Real-Time MNQ Futures Streaming  |  1m + 30s bars")
    if engine:
        print("Trading engine: ACTIVE (signals logged to output/live/)")
    else:
        print("Trading engine: OFF (--no-engine mode)")
    print("=" * 70)

    try:
        # ── token (auto-refreshes if expired) ──
        print("\nChecking token...")
        access_token = get_valid_access_token()
        if not access_token:
            print("✗ Could not obtain a valid access token")
            print("  Run: python3 token_manager.py --refresh")
            return False

        # ── /userPreference → WebSocket URL + client IDs ──
        print("Fetching streamer connection info...")
        resp = httpx.get(
            "https://api.schwabapi.com/trader/v1/userPreference",
            headers={"Authorization": f"Bearer {access_token}",
                     "Accept": "application/json"},
        )
        if resp.status_code != 200:
            print(f"✗ userPreference {resp.status_code}: {resp.text[:200]}")
            return False

        prefs    = resp.json()
        pref     = prefs if isinstance(prefs, dict) else prefs[0]
        streamer = pref['streamerInfo'][0]

        ws_url    = streamer['streamerSocketUrl']
        client_id = streamer['schwabClientCustomerId']
        correl_id = streamer['schwabClientCorrelId']
        channel   = streamer['schwabClientChannel']
        func_id   = streamer['schwabClientFunctionId']

        print(f"✓ WebSocket: {ws_url}")

        # ── connect ──
        ssl_ctx = ssl.create_default_context(cafile=certifi.where())
        bar30   = Bar30s()

        async with websockets.connect(ws_url, ssl=ssl_ctx) as ws:
            print("✓ Connected\n")

            # LOGIN
            await ws.send(json.dumps({"requests": [{
                "service": "ADMIN", "command": "LOGIN", "requestid": "1",
                "SchwabClientCustomerId": client_id,
                "SchwabClientCorrelId":  correl_id,
                "parameters": {
                    "Authorization":          access_token,
                    "SchwabClientChannel":    channel,
                    "SchwabClientFunctionId": func_id,
                },
            }]}))
            login_resp = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
            code = (login_resp.get('response', [{}])[0]
                              .get('content', {}).get('code'))
            if code != 0:
                print(f"✗ Login failed (code={code})")
                return False
            print("✓ Login successful")

            # SUBS — CHART_FUTURES → native 1-minute OHLCV bars
            # Fields: 0=key 1=chartTime 2=open 3=high 4=low 5=close 6=volume
            await ws.send(json.dumps({"requests": [{
                "service": "CHART_FUTURES", "command": "SUBS", "requestid": "2",
                "SchwabClientCustomerId": client_id,
                "SchwabClientCorrelId":  correl_id,
                "parameters": {"keys": "/MNQ", "fields": "0,1,2,3,4,5,6"},
            }]}))
            await asyncio.wait_for(ws.recv(), timeout=5.0)
            print("✓ Subscribed CHART_FUTURES  → 1m bars (native)")

            # SUBS — LEVELONE_FUTURES → ticks we aggregate into 30s bars
            # Fields: 0=symbol 3=lastPrice 8=totalVolume 9=lastSize 11=tradeTime
            await ws.send(json.dumps({"requests": [{
                "service": "LEVELONE_FUTURES", "command": "SUBS", "requestid": "3",
                "SchwabClientCustomerId": client_id,
                "SchwabClientCorrelId":  correl_id,
                "parameters": {"keys": "/MNQ", "fields": "0,3,8,9,11"},
            }]}))
            await asyncio.wait_for(ws.recv(), timeout=5.0)
            print("✓ Subscribed LEVELONE_FUTURES → 30s bars (tick aggregation)")

            print("\n" + "=" * 70)
            print(" 1m  = CHART_FUTURES (closes on the minute)")
            print(" 30s = LEVELONE_FUTURES ticks, emitted on each 30s boundary")
            print("=" * 70)
            print("(Ctrl+C to stop)\n")

            # ── background token refresh (every 25 min) ──
            async def refresh_token_task():
                """Refresh access token every 25 minutes to stay ahead of 30-min expiry."""
                while True:
                    await asyncio.sleep(25 * 60)
                    try:
                        new_token = get_valid_access_token()
                        if new_token:
                            nonlocal access_token
                            access_token = new_token
                            print(f"[{datetime.now().strftime('%H:%M:%S')}] ✓ Token refreshed")
                    except Exception as e:
                        print(f"[{datetime.now().strftime('%H:%M:%S')}] ✗ Token refresh failed: {e}")

            refresh_task = asyncio.create_task(refresh_token_task())

            # ── message loop ──
            try:
                while True:
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=10.0)
                        msg = json.loads(raw)

                        if 'notify' in msg:
                            continue   # heartbeat, ignore

                        for item in msg.get('data', []):
                            svc     = item.get('service')
                            content = item.get('content', [])

                            # 1m bars from CHART_FUTURES
                            if svc == 'CHART_FUTURES':
                                for bar in content:
                                    if all(bar.get(k) is not None
                                           for k in ('1', '2', '3', '4', '5', '6')):
                                        _print_1m(bar)
                                        if engine:
                                            engine.on_bar_1m(bar)

                            # 30s bars: aggregate LEVELONE_FUTURES ticks
                            elif svc == 'LEVELONE_FUTURES':
                                for tick in content:
                                    last       = tick.get('3')
                                    total_vol  = tick.get('8')
                                    trade_time = tick.get('11')
                                    symbol     = tick.get('key', '/MNQ')

                                    # skip partial updates (no last price or time)
                                    if None in (last, total_vol, trade_time):
                                        continue

                                    completed = bar30.update(
                                        symbol, last,
                                        int(total_vol), int(trade_time)
                                    )
                                    if completed:
                                        _print_30s(completed)
                                        if engine:
                                            engine.on_bar_30s(completed)

                    except asyncio.TimeoutError:
                        continue   # no data in 10s window — keep waiting

            except KeyboardInterrupt:
                print("\nStopping...")
                refresh_task.cancel()
                try:
                    await refresh_task
                except asyncio.CancelledError:
                    pass
                await ws.send(json.dumps({"requests": [{
                    "service": "ADMIN", "command": "LOGOUT", "requestid": "99",
                    "SchwabClientCustomerId": client_id,
                    "SchwabClientCorrelId":  correl_id,
                    "parameters": {},
                }]}))
                print("✓ Logged out")

                # Save + print session summary
                if engine:
                    engine.save_trades_csv()
                    engine.save_rejections_csv()
                    engine.print_summary()

                return True

    except Exception as e:
        print(f"\n✗ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="MNQ stream + V7+ trading engine")
    p.add_argument("--no-engine", action="store_true",
                   help="Stream raw bars only — do not load models or evaluate signals")
    args = p.parse_args()

    engine = None
    if not args.no_engine:
        from live_trader import TradingEngine
        engine = TradingEngine()          # trains models at startup

    success = asyncio.run(stream_mnq(engine=engine))
    exit(0 if success else 1)
