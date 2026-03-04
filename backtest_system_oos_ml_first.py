#!/usr/bin/env python3
"""ML-first OOS backtest for 9:30-zone momentum setups.

Design goals:
  - Learn take/skip from labeled behavior, not rigid rule gates.
  - Keep only minimal hard constraints (time window, pivot invalidation, daily cap).
  - Reduce low-structure overtrading right off open via soft penalties + spacing.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pandas.api.types import is_categorical_dtype, is_object_dtype, is_string_dtype
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from xgboost import XGBClassifier, XGBRegressor
    XGB_IMPORT_ERROR = ""
except Exception:
    XGBClassifier = None
    XGBRegressor = None
    XGB_IMPORT_ERROR = "xgboost import failed (likely missing libomp on macOS)."


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ML-first OOS backtest.")
    p.add_argument("--train-features", default="output/v0_930_features.csv")
    p.add_argument("--bars-30s", default="output/market/mnq_30s.csv")
    p.add_argument("--bars-1m", default="output/market/mnq_1m.csv")
    p.add_argument("--test-month", default="2025-04", help="YYYY-MM")
    p.add_argument("--out-dir", default="output/oos")
    p.add_argument("--entry-start", default="09:35:00")
    p.add_argument("--entry-end", default="10:30:00")
    p.add_argument("--force-exit", default="10:35:00")  # Original early exit
    p.add_argument("--max-trades-per-day", type=int, default=3)  # Allow 3 trades/day
    p.add_argument("--sample-every-n-bars", type=int, default=2, help="Use every Nth 30s bar as candidate (2=1m cadence).")
    p.add_argument("--min-spacing-minutes", type=float, default=4.0)
    p.add_argument("--min-valid-prob", type=float, default=0.58)
    p.add_argument("--min-win-prob", type=float, default=0.52)
    p.add_argument("--min-score", type=float, default=0.60)
    p.add_argument(
        "--model-family",
        choices=["auto", "rf", "xgb", "hybrid"],
        default="auto",
        help="Primary ML model family for entry models.",
    )
    p.add_argument("--mistake-feedback-csv", default="", help="Optional CSV of reviewed mistakes to learn penalty patterns.")
    p.add_argument("--mistake-penalty-weight", type=float, default=0.22, help="Score penalty weight for learned mistake risk.")
    p.add_argument("--enable-scale-in", action="store_true", help="Enable state-machine driven scale-ins.")
    p.add_argument("--max-adds", type=int, default=1)
    p.add_argument("--add-size", type=float, default=0.5, help="Add size as fraction of base unit.")
    p.add_argument("--scale-in-min-profit-mult", type=float, default=0.8, help="Require base profit >= this * pb_min before adding.")
    p.add_argument("--scale-in-close-in-side-min", type=float, default=0.65, help="Min close-in-side on continuation bar for add.")
    p.add_argument("--scale-in-body-ratio-min", type=float, default=0.45, help="Min candle body ratio for add.")
    p.add_argument("--scale-in-cooldown-bars", type=int, default=3, help="Min 30s bars between adds.")
    p.add_argument("--min-pattern-score", type=float, default=0.0)
    p.add_argument("--point-value", type=float, default=2.0)
    p.add_argument("--tick-size", type=float, default=0.25)
    return p.parse_args()


def _prepare_bars(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["date"] = df["timestamp"].dt.date
    for c in ("open", "high", "low", "close"):
        df[c] = df[c].astype(float)
    df["range"] = df["high"] - df["low"]
    return df


def _velocity(df: pd.DataFrame, idx: int, lookback: int) -> float:
    if idx - lookback < 0:
        return np.nan
    return float((df.iloc[idx]["close"] - df.iloc[idx - lookback]["close"]) / lookback)


def _nvelocity(df: pd.DataFrame, idx: int, lookback: int, rng_window: int) -> float:
    v = _velocity(df, idx, lookback)
    if np.isnan(v):
        return np.nan
    lo = max(0, idx - rng_window + 1)
    avg_r = float(df.iloc[lo : idx + 1]["range"].mean())
    return 0.0 if avg_r <= 0 else float(v / avg_r)


def _candle_strength(df: pd.DataFrame, idx: int, side: str) -> Dict[str, float]:
    row = df.iloc[idx]
    o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
    rng = max(h - l, 1e-9)
    body_ratio = abs(c - o) / rng
    close_pos = (c - l) / rng
    close_in_side = close_pos if side == "long" else (1.0 - close_pos)
    dir_sign = 1.0 if c >= o else -1.0
    return {"body_ratio": body_ratio, "dir_sign": dir_sign, "close_in_side": close_in_side}


def _rolling_mom(df: pd.DataFrame, idx: int, side: str, window: int) -> Dict[str, float]:
    lo = max(0, idx - window + 1)
    part = df.iloc[lo : idx + 1]
    if part.empty:
        return {"dir_ratio": np.nan, "slope": np.nan}
    up = side == "long"
    dir_ratio = ((part["close"] >= part["open"]) if up else (part["close"] <= part["open"])).mean()
    slope = (float(part.iloc[-1]["close"]) - float(part.iloc[0]["close"])) / max(len(part) - 1, 1)
    if not up:
        slope = -slope
    return {"dir_ratio": float(dir_ratio), "slope": float(slope)}


def _find_930_zone(day1: pd.DataFrame) -> Optional[Tuple[float, float]]:
    z = day1[day1["timestamp"].dt.strftime("%H:%M:%S") == "09:30:00"]
    if z.empty:
        return None
    return float(z.iloc[0]["high"]), float(z.iloc[0]["low"])


def _first_leg_pivot(day1: pd.DataFrame, side: str, zone_hi: float, zone_lo: float, now: pd.Timestamp, tick: float) -> Dict[str, float]:
    intra = day1[(day1["timestamp"] >= pd.Timestamp(f"{now.date()} 09:30:00")) & (day1["timestamp"] <= now)].copy()
    if intra.empty:
        return {
            "first_break_seen": 0.0,
            "entry_before_rebreak": np.nan,
            "pivot_retracement_pct": np.nan,
            "pivot_level": np.nan,
            "wick_through_other_side_pct": np.nan,
            "close_break_other_side": 0.0,
        }

    if side == "long":
        br = intra["high"] >= zone_hi + tick
    else:
        br = intra["low"] <= zone_lo - tick
    if not br.any():
        return {
            "first_break_seen": 0.0,
            "entry_before_rebreak": np.nan,
            "pivot_retracement_pct": np.nan,
            "pivot_level": np.nan,
            "wick_through_other_side_pct": np.nan,
            "close_break_other_side": 0.0,
        }

    bidx = int(np.argmax(br.values))
    after = intra.iloc[bidx:].copy()
    if side == "long":
        pb = after["close"] <= zone_hi + (2 * tick)
        first_leg_ext = float(after.iloc[: max(1, int(np.argmax(pb.values)) + 1)]["high"].max()) if pb.any() else float(after["high"].max())
    else:
        pb = after["close"] >= zone_lo - (2 * tick)
        first_leg_ext = float(after.iloc[: max(1, int(np.argmax(pb.values)) + 1)]["low"].min()) if pb.any() else float(after["low"].min())

    pullback = after.iloc[int(np.argmax(pb.values)) :] if pb.any() else after
    zone_range = max(zone_hi - zone_lo, tick)
    if side == "long":
        pivot = float(pullback["low"].min())
        leg_span = max(first_leg_ext - zone_hi, tick)
        retr = (first_leg_ext - pivot) / leg_span
        rebreak = int((pullback["high"] > first_leg_ext).any())
        wick_other = max(0.0, zone_lo - pivot) / zone_range
        close_break_other = float((pullback["close"] < (zone_lo - 2 * tick)).any())
    else:
        pivot = float(pullback["high"].max())
        leg_span = max(zone_lo - first_leg_ext, tick)
        retr = (pivot - first_leg_ext) / leg_span
        rebreak = int((pullback["low"] < first_leg_ext).any())
        wick_other = max(0.0, pivot - zone_hi) / zone_range
        close_break_other = float((pullback["close"] > (zone_hi + 2 * tick)).any())

    return {
        "first_break_seen": 1.0,
        "entry_before_rebreak": float(1 - rebreak),
        "pivot_retracement_pct": float(retr),
        "pivot_level": pivot,
        "wick_through_other_side_pct": float(wick_other),
        "close_break_other_side": close_break_other,
    }


def _pattern_soft_score(row: Dict[str, float]) -> float:
    side = row["side"]
    if side == "long":
        prox = 1.0 - min(abs(float(row["dist_to_zone_high_pct_of_range"])), 2.0) / 2.0
    else:
        prox = 1.0 - min(abs(float(row["dist_to_zone_low_pct_of_range"])), 2.0) / 2.0
    prox = float(np.clip(prox, 0, 1))
    retr = float(row.get("pivot_retracement_pct", 1.0))
    retr_soft = float(np.exp(-((min(retr, 2.2) - 0.9) ** 2) / 0.9))
    wick = float(np.clip(row.get("wick_through_other_side_pct", 0.0), 0, 1.5))
    wick_soft = float(np.clip(1.0 - (wick / 1.5), 0, 1))
    continuation = float(
        0.45 * np.clip(row.get("mom30_dir_ratio_2", 0.0), 0, 1)
        + 0.25 * np.clip(row.get("mom30_dir_ratio_4", 0.0), 0, 1)
        + 0.20 * np.clip(row.get("close_in_side_30s", 0.0), 0, 1)
        + 0.10 * np.clip(row.get("mom1_dir_ratio_2", 0.0), 0, 1)
    )
    return float(np.clip(0.30 * prox + 0.25 * retr_soft + 0.15 * wick_soft + 0.30 * continuation, 0, 1))


def _feature_row(day30: pd.DataFrame, day1: pd.DataFrame, i30: int, i1: int, side: str, tick: float) -> Optional[Dict[str, float]]:
    now = pd.Timestamp(day30.iloc[i30]["timestamp"])
    zone = _find_930_zone(day1)
    if zone is None:
        return None
    zone_hi, zone_lo = zone
    zone_range = max(zone_hi - zone_lo, tick)
    entry = float(day30.iloc[i30]["close"])

    c30 = _candle_strength(day30, i30, side)
    c1 = _candle_strength(day1, i1, side)
    m30_2 = _rolling_mom(day30, i30, side, 2)
    m30_4 = _rolling_mom(day30, i30, side, 4)
    m30_10 = _rolling_mom(day30, i30, side, 10)
    m1_2 = _rolling_mom(day1, i1, side, 2)
    m1_5 = _rolling_mom(day1, i1, side, 5)
    m1_10 = _rolling_mom(day1, i1, side, 10)
    leg = _first_leg_pivot(day1, side, zone_hi, zone_lo, now, tick)

    out = {
        "open_dt": now,
        "open_date": str(now.date()),
        "entry_time": now.strftime("%H:%M:%S"),
        "entry_within_window": 1,
        "side": side,
        "tag_930_zone_bnr": 1,
        "tag_high_displacement": 0,
        "tag_930_instant_reclaim": 0,
        "day_bnr_fail_count_before_trade": 0,
        "dist_to_zone_high_pct_of_range": (entry - zone_hi) / zone_range,
        "dist_to_zone_low_pct_of_range": (entry - zone_lo) / zone_range,
        "velocity_30s_2m": _velocity(day30, i30, 4),
        "velocity_30s_5m": _velocity(day30, i30, 10),
        "velocity_1m_3m": _velocity(day1, i1, 3),
        "velocity_1m_5m": _velocity(day1, i1, 5),
        "velocity_1m_10m": _velocity(day1, i1, 10),
        "nvelocity_30s_2m": _nvelocity(day30, i30, 4, 20),
        "nvelocity_1m_5m": _nvelocity(day1, i1, 5, 20),
        "body_ratio_30s": c30["body_ratio"],
        "body_ratio_1m": c1["body_ratio"],
        "dir_sign_30s": c30["dir_sign"],
        "dir_sign_1m": c1["dir_sign"],
        "close_in_side_30s": c30["close_in_side"],
        "close_in_side_1m": c1["close_in_side"],
        "mom30_dir_ratio_2": m30_2["dir_ratio"],
        "mom30_dir_ratio_4": m30_4["dir_ratio"],
        "mom30_dir_ratio_10": m30_10["dir_ratio"],
        "mom30_body_ratio_4": np.nan,
        "mom30_slope_4": m30_4["slope"],
        "mom30_slope_10": m30_10["slope"],
        "mom1_dir_ratio_2": m1_2["dir_ratio"],
        "mom1_dir_ratio_5": m1_5["dir_ratio"],
        "mom1_dir_ratio_10": m1_10["dir_ratio"],
        "mom1_body_ratio_5": np.nan,
        "mom1_slope_5": m1_5["slope"],
        "mom1_slope_10": m1_10["slope"],
        "first_break_seen": leg["first_break_seen"],
        "pivot_retracement_pct": leg["pivot_retracement_pct"],
        "entry_before_rebreak": leg["entry_before_rebreak"],
        "wick_through_other_side_pct": leg["wick_through_other_side_pct"],
        "close_break_other_side": leg["close_break_other_side"],
        "pivot_level": leg["pivot_level"],
        "entry_price": entry,
    }
    out["pattern_soft_score"] = _pattern_soft_score(out)
    return out


def _fit_models(train_df: pd.DataFrame, feature_cols: List[str], model_family: str) -> Tuple[Pipeline, Pipeline, Pipeline, Pipeline, str]:
    X = train_df[feature_cols].copy()
    y_valid = (train_df["setup_valid"].astype(str).str.lower() == "yes").astype(int).to_numpy()
    y_long = (train_df["side"].astype(str).str.lower() == "long").astype(int).to_numpy()
    y_win = (train_df["net_pnl"].astype(float) > 0.0).astype(int).to_numpy()
    y_pnl = train_df["net_pnl"].to_numpy(dtype=float)

    cat_cols = [c for c in feature_cols if c in X.columns and (is_object_dtype(X[c]) or is_string_dtype(X[c]) or is_categorical_dtype(X[c]))]
    num_cols = [c for c in feature_cols if c not in cat_cols]
    prep = ColumnTransformer(
        transformers=[
            ("cat", Pipeline(steps=[("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
            ("num", Pipeline(steps=[("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ],
        remainder="drop",
    )

    def clf(family: str) -> Pipeline:
        if family == "xgb":
            return Pipeline(
                steps=[
                    ("prep", prep),
                    (
                        "xgb",
                        XGBClassifier(
                            n_estimators=320,
                            max_depth=4,
                            learning_rate=0.05,
                            subsample=0.85,
                            colsample_bytree=0.85,
                            objective="binary:logistic",
                            eval_metric="logloss",
                            random_state=42,
                            n_jobs=-1,
                        ),
                    ),
                ]
            )
        return Pipeline(
            steps=[
                ("prep", prep),
                ("rf", RandomForestClassifier(n_estimators=180, max_depth=8, min_samples_leaf=2, class_weight="balanced_subsample", random_state=42, n_jobs=-1)),
            ]
        )

    def reg(family: str) -> Pipeline:
        if family == "xgb":
            return Pipeline(
                steps=[
                    ("prep", prep),
                    (
                        "xgb",
                        XGBRegressor(
                            n_estimators=320,
                            max_depth=4,
                            learning_rate=0.05,
                            subsample=0.85,
                            colsample_bytree=0.85,
                            objective="reg:squarederror",
                            random_state=42,
                            n_jobs=-1,
                        ),
                    ),
                ]
            )
        return Pipeline(
            steps=[
                ("prep", prep),
                ("rf", RandomForestRegressor(n_estimators=180, max_depth=8, min_samples_leaf=2, random_state=42, n_jobs=-1)),
            ]
        )

    # Resolve family once for all entry models.
    if model_family == "rf":
        family = "rf"
    elif model_family == "xgb":
        family = "xgb" if (XGBClassifier is not None and XGBRegressor is not None) else "rf"
    else:
        family = "xgb" if (XGBClassifier is not None and XGBRegressor is not None) else "rf"
    m_valid = clf(family)
    m_dir = clf(family)
    m_win = clf(family)
    m_pnl = reg(family)
    m_valid.fit(X, y_valid)
    m_dir.fit(X, y_long)
    m_win.fit(X, y_win)
    m_pnl.fit(X, y_pnl)
    return m_valid, m_dir, m_win, m_pnl, family


def _fit_mistake_model(
    pos_df: pd.DataFrame,
    neg_df: pd.DataFrame,
    feature_cols: List[str],
) -> Optional[Pipeline]:
    if pos_df.empty or neg_df.empty:
        return None
    fit = pd.concat([pos_df, neg_df], ignore_index=True)
    y = np.array([1] * len(pos_df) + [0] * len(neg_df), dtype=int)
    if len(np.unique(y)) < 2:
        return None
    X = fit[feature_cols].copy()
    cat_cols = [c for c in feature_cols if c in X.columns and (is_object_dtype(X[c]) or is_string_dtype(X[c]) or is_categorical_dtype(X[c]))]
    num_cols = [c for c in feature_cols if c not in cat_cols]
    prep = ColumnTransformer(
        transformers=[
            ("cat", Pipeline(steps=[("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
            ("num", Pipeline(steps=[("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ],
        remainder="drop",
    )
    model = Pipeline(
        steps=[
            ("prep", prep),
            ("rf", RandomForestClassifier(n_estimators=260, max_depth=9, min_samples_leaf=2, class_weight="balanced_subsample", random_state=42, n_jobs=-1)),
        ]
    )
    w = np.where(y == 1, 4.0, 1.0)
    model.fit(X, y, rf__sample_weight=w)
    return model


def _is_entry_mistake_text(text: str) -> bool:
    s = str(text or "").strip().lower()
    if not s:
        return False
    # Keep mistake feedback focused on entry selection; exit behavior is handled elsewhere.
    exit_terms = (
        "exit",
        "exited",
        "take profit",
        "took profit",
        "weakness",
        "hold too long",
        "held too long",
        "didn't hold",
        "did not hold",
        "scale out",
        "trailing stop",
        "trail stop",
    )
    return not any(t in s for t in exit_terms)


def _sigmoid_scaled(v: float, scale: float = 1600.0) -> float:
    return float(1.0 / (1.0 + np.exp(-v / scale)))


def _minutes_from_open(ts: pd.Timestamp) -> float:
    start = pd.Timestamp(f"{ts.date()} 09:30:00")
    return float((ts - start).total_seconds() / 60.0)


def _simulate_trade(
    day30: pd.DataFrame,
    day1: pd.DataFrame,
    entry_ts: pd.Timestamp,
    side: str,
    entry_price: float,
    pivot_level: float,
    force_exit_time: str,
    enable_scale_in: bool = False,
    max_adds: int = 1,
    add_size: float = 0.5,
    scale_in_min_profit_mult: float = 0.8,
    scale_in_close_in_side_min: float = 0.65,
    scale_in_body_ratio_min: float = 0.45,
    scale_in_cooldown_bars: int = 3,
) -> Tuple[pd.Timestamp, float, str, float, float, int]:
    end_ts = pd.Timestamp(f"{entry_ts.date()} {force_exit_time}")
    post30 = day30[(day30["timestamp"] > entry_ts) & (day30["timestamp"] <= end_ts)].copy()
    post1 = day1[(day1["timestamp"] > entry_ts) & (day1["timestamp"] <= end_ts)].copy()
    if post30.empty:
        return entry_ts, entry_price, "no_forward_bars", 0.0, 1.0, 0

    post1 = post1.sort_values("timestamp").reset_index(drop=True)
    post30 = post30.sort_values("timestamp").reset_index(drop=True)

    avg_range = float(post30["range"].replace([np.inf, -np.inf], np.nan).dropna().median()) if len(post30) else 0.0
    avg_range = max(avg_range, 0.50)
    pb_min = max(avg_range * 0.65, 1.00)
    cont_buffer = max(avg_range * 0.20, 0.25)
    trail_buffer = max(avg_range * 0.35, 0.50)

    impulse_extreme = entry_price
    pullback_active = False
    pullback_extreme = entry_price
    bars_since_pullback = 0
    wave_count = 0
    weakness_pulses = 0
    trail_level = np.nan

    # Position tranches: list of (entry_price, qty). Base position is 1.0 unit.
    tranches: List[Tuple[float, float]] = [(entry_price, 1.0)]
    realized_pnl_points = 0.0
    adds_taken = 0
    last_add_bar_idx = -10_000

    closes: List[float] = []
    i1_ptr = 0
    post1_ts = post1["timestamp"].tolist()
    post1_close = post1["close"].tolist()

    for bar_idx, (_, r30) in enumerate(post30.iterrows()):
        t = pd.Timestamp(r30["timestamp"])
        o = float(r30["open"])
        h = float(r30["high"])
        l = float(r30["low"])
        c = float(r30["close"])
        closes.append(c)

        # Hard invalidation: 1m close through pivot.
        while i1_ptr < len(post1_ts) and pd.Timestamp(post1_ts[i1_ptr]) <= t:
            c1 = float(post1_close[i1_ptr])
            t1 = pd.Timestamp(post1_ts[i1_ptr])
            i1_ptr += 1
            if side == "long" and c1 <= pivot_level:
                total = realized_pnl_points + sum((c1 - ep) * q for ep, q in tranches)
                avg_entry = float(np.average([ep for ep, _ in tranches], weights=[q for _, q in tranches])) if tranches else entry_price
                return t1, c1, "pivot_stop_close_1m", float(total), avg_entry, adds_taken
            if side == "short" and c1 >= pivot_level:
                total = realized_pnl_points + sum((ep - c1) * q for ep, q in tranches)
                avg_entry = float(np.average([ep for ep, _ in tranches], weights=[q for _, q in tranches])) if tranches else entry_price
                return t1, c1, "pivot_stop_close_1m", float(total), avg_entry, adds_taken

        if side == "long":
            if not pullback_active:
                impulse_extreme = max(impulse_extreme, h)
            drawdown = impulse_extreme - c
            if drawdown >= pb_min:
                if not pullback_active:
                    pullback_active = True
                    pullback_extreme = l
                    bars_since_pullback = 0
                else:
                    pullback_extreme = min(pullback_extreme, l)

            if pullback_active:
                bars_since_pullback += 1
                if h >= impulse_extreme + cont_buffer:
                    wave_count += 1
                    pullback_active = False
                    if wave_count >= 1:
                        new_trail = pullback_extreme - trail_buffer
                        trail_level = new_trail if np.isnan(trail_level) else max(trail_level, new_trail)
                    impulse_extreme = max(impulse_extreme, h)
                elif bars_since_pullback >= 5 and c <= (pullback_extreme + 0.15 * pb_min):
                    weakness_pulses += 1
                    pullback_active = False

            if wave_count >= 1 and len(closes) >= 4:
                last4 = np.array(closes[-4:], dtype=float)
                adverse_count = int((np.diff(last4) < 0).sum())
                close_in_side = (c - l) / max(h - l, 1e-9)
                momentum_flip = adverse_count >= 3 or close_in_side < 0.30 or (c < o and (o - c) / max(h - l, 1e-9) > 0.55)
                retrace = impulse_extreme - c
                retrace_limit = pb_min * (1.3 + 0.45 * wave_count)
                if momentum_flip and retrace >= 0.75 * retrace_limit:
                    weakness_pulses += 1
                else:
                    weakness_pulses = max(0, weakness_pulses - 1)

            if wave_count >= 1 and not np.isnan(trail_level) and c <= trail_level:
                total = realized_pnl_points + sum((c - ep) * q for ep, q in tranches)
                avg_entry = float(np.average([ep for ep, _ in tranches], weights=[q for _, q in tranches])) if tranches else entry_price
                return t, c, "structure_trail_wave", float(total), avg_entry, adds_taken
            if wave_count >= 1 and weakness_pulses >= 2:
                # De-risk add-ons first on first persistent weakness pulse.
                if enable_scale_in and len(tranches) > 1:
                    ep, q = tranches.pop()  # remove latest add first
                    realized_pnl_points += (c - ep) * q
                    weakness_pulses = max(0, weakness_pulses - 1)
                else:
                    total = realized_pnl_points + sum((c - ep) * q for ep, q in tranches)
                    avg_entry = float(np.average([ep for ep, _ in tranches], weights=[q for _, q in tranches])) if tranches else entry_price
                    return t, c, "weakness_injection_exit", float(total), avg_entry, adds_taken

            # Scale-in trigger: only after at least one confirmed wave and no active weakness pressure.
            if (
                enable_scale_in
                and wave_count >= 1
                and adds_taken < max(0, int(max_adds))
                and weakness_pulses == 0
                and (bar_idx - last_add_bar_idx) >= max(1, int(scale_in_cooldown_bars))
            ):
                rng = max(h - l, 1e-9)
                body_ratio = abs(c - o) / rng
                close_in_side = (c - l) / rng
                base_profit_pts = c - entry_price
                if (
                    base_profit_pts >= scale_in_min_profit_mult * pb_min
                    and (c > o)
                    and close_in_side >= float(scale_in_close_in_side_min)
                    and body_ratio >= float(scale_in_body_ratio_min)
                    and c >= impulse_extreme - cont_buffer
                ):
                    q = max(0.0, float(add_size))
                    if q > 0:
                        tranches.append((c, q))
                        adds_taken += 1
                        last_add_bar_idx = bar_idx
        else:
            if not pullback_active:
                impulse_extreme = min(impulse_extreme, l)
            drawdown = c - impulse_extreme
            if drawdown >= pb_min:
                if not pullback_active:
                    pullback_active = True
                    pullback_extreme = h
                    bars_since_pullback = 0
                else:
                    pullback_extreme = max(pullback_extreme, h)

            if pullback_active:
                bars_since_pullback += 1
                if l <= impulse_extreme - cont_buffer:
                    wave_count += 1
                    pullback_active = False
                    if wave_count >= 1:
                        new_trail = pullback_extreme + trail_buffer
                        trail_level = new_trail if np.isnan(trail_level) else min(trail_level, new_trail)
                    impulse_extreme = min(impulse_extreme, l)
                elif bars_since_pullback >= 5 and c >= (pullback_extreme - 0.15 * pb_min):
                    weakness_pulses += 1
                    pullback_active = False

            if wave_count >= 1 and len(closes) >= 4:
                last4 = np.array(closes[-4:], dtype=float)
                adverse_count = int((np.diff(last4) > 0).sum())
                close_in_side = (h - c) / max(h - l, 1e-9)
                momentum_flip = adverse_count >= 3 or close_in_side < 0.30 or (c > o and (c - o) / max(h - l, 1e-9) > 0.55)
                retrace = c - impulse_extreme
                retrace_limit = pb_min * (1.3 + 0.45 * wave_count)
                if momentum_flip and retrace >= 0.75 * retrace_limit:
                    weakness_pulses += 1
                else:
                    weakness_pulses = max(0, weakness_pulses - 1)

            if wave_count >= 1 and not np.isnan(trail_level) and c >= trail_level:
                total = realized_pnl_points + sum((ep - c) * q for ep, q in tranches)
                avg_entry = float(np.average([ep for ep, _ in tranches], weights=[q for _, q in tranches])) if tranches else entry_price
                return t, c, "structure_trail_wave", float(total), avg_entry, adds_taken
            if wave_count >= 1 and weakness_pulses >= 2:
                if enable_scale_in and len(tranches) > 1:
                    ep, q = tranches.pop()
                    realized_pnl_points += (ep - c) * q
                    weakness_pulses = max(0, weakness_pulses - 1)
                else:
                    total = realized_pnl_points + sum((ep - c) * q for ep, q in tranches)
                    avg_entry = float(np.average([ep for ep, _ in tranches], weights=[q for _, q in tranches])) if tranches else entry_price
                    return t, c, "weakness_injection_exit", float(total), avg_entry, adds_taken

            if (
                enable_scale_in
                and wave_count >= 1
                and adds_taken < max(0, int(max_adds))
                and weakness_pulses == 0
                and (bar_idx - last_add_bar_idx) >= max(1, int(scale_in_cooldown_bars))
            ):
                rng = max(h - l, 1e-9)
                body_ratio = abs(c - o) / rng
                close_in_side = (h - c) / rng
                base_profit_pts = entry_price - c
                if (
                    base_profit_pts >= scale_in_min_profit_mult * pb_min
                    and (c < o)
                    and close_in_side >= float(scale_in_close_in_side_min)
                    and body_ratio >= float(scale_in_body_ratio_min)
                    and c <= impulse_extreme + cont_buffer
                ):
                    q = max(0.0, float(add_size))
                    if q > 0:
                        tranches.append((c, q))
                        adds_taken += 1
                        last_add_bar_idx = bar_idx

    final_t = pd.Timestamp(post30.iloc[-1]["timestamp"])
    final_c = float(post30.iloc[-1]["close"])
    if side == "long":
        total = realized_pnl_points + sum((final_c - ep) * q for ep, q in tranches)
    else:
        total = realized_pnl_points + sum((ep - final_c) * q for ep, q in tranches)
    avg_entry = float(np.average([ep for ep, _ in tranches], weights=[q for _, q in tranches])) if tranches else entry_price
    return final_t, final_c, "time_exit", float(total), avg_entry, adds_taken


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    train = pd.read_csv(args.train_features)
    train["open_dt"] = pd.to_datetime(train["open_dt"])
    b30 = _prepare_bars(args.bars_30s)
    b1 = _prepare_bars(args.bars_1m)

    feature_cols = [
        "side",
        "entry_time",
        "entry_within_window",
        "day_bnr_fail_count_before_trade",
        "tag_930_zone_bnr",
        "tag_high_displacement",
        "tag_930_instant_reclaim",
        "dist_to_zone_high_pct_of_range",
        "dist_to_zone_low_pct_of_range",
        "velocity_30s_2m",
        "velocity_30s_5m",
        "velocity_1m_3m",
        "velocity_1m_5m",
        "velocity_1m_10m",
        "nvelocity_30s_2m",
        "nvelocity_1m_5m",
        "body_ratio_30s",
        "body_ratio_1m",
        "dir_sign_30s",
        "dir_sign_1m",
        "close_in_side_30s",
        "close_in_side_1m",
        "mom30_dir_ratio_2",
        "mom30_dir_ratio_4",
        "mom30_dir_ratio_10",
        "mom30_body_ratio_4",
        "mom30_slope_4",
        "mom30_slope_10",
        "mom1_dir_ratio_2",
        "mom1_dir_ratio_5",
        "mom1_dir_ratio_10",
        "mom1_body_ratio_5",
        "mom1_slope_5",
        "mom1_slope_10",
        "first_break_seen",
        "pivot_retracement_pct",
        "entry_before_rebreak",
        "wick_through_other_side_pct",
        "close_break_other_side",
        "pattern_soft_score",
    ]
    train = train[[c for c in train.columns if c in set(feature_cols) | {"setup_valid", "net_pnl", "open_dt", "side"}]].copy()
    for c in feature_cols:
        if c not in train.columns:
            train[c] = np.nan
    if args.model_family == "hybrid":
        # Hybrid mode: RF for entry-gate probabilities, XGB for pnl ranking.
        rf_valid, rf_dir, rf_win, rf_pnl, rf_used = _fit_models(train, feature_cols, "rf")
        _, _, _, x_pnl, x_used = _fit_models(train, feature_cols, "xgb")
        m_valid, m_dir, m_win = rf_valid, rf_dir, rf_win
        m_pnl = x_pnl if x_used == "xgb" else rf_pnl
        model_family_used = "hybrid_rf_gate_xgb_rank" if x_used == "xgb" else "hybrid_rf_only_fallback"
        if x_used != "xgb":
            print(f"Warning: requested hybrid but xgb unavailable for ranking. {XGB_IMPORT_ERROR}")
    else:
        m_valid, m_dir, m_win, m_pnl, model_family_used = _fit_models(train, feature_cols, args.model_family)
        if args.model_family == "xgb" and model_family_used != "xgb":
            print(f"Warning: requested model_family=xgb but using rf. {XGB_IMPORT_ERROR}")

    # Optional feedback learning: train a mistake-risk model from reviewed mistakes.
    mistake_model: Optional[Pipeline] = None
    if args.mistake_feedback_csv and os.path.exists(args.mistake_feedback_csv):
        fb = pd.read_csv(args.mistake_feedback_csv)
        need = {"Open Date", "Open Time", "Side"}
        if need.issubset(set(fb.columns)):
            fb = fb.copy()
            fb["open_dt"] = pd.to_datetime(
                fb["Open Date"].astype(str) + " " + fb["Open Time"].astype(str).str.split().str[0],
                errors="coerce",
            )
            fb["side"] = fb["Side"].astype(str).str.lower().str.strip()
            fb = fb.dropna(subset=["open_dt"]).reset_index(drop=True)
            # only rows that actually have mistake text
            if "Mistakes" in fb.columns:
                fb = fb[fb["Mistakes"].fillna("").astype(str).str.strip() != ""].copy()
                # Prefer explicit scope when provided in review CSV; fall back to text heuristic.
                if "Mistake Scope" in fb.columns:
                    scope = fb["Mistake Scope"].fillna("").astype(str).str.lower().str.strip()
                    fb = fb[scope.isin({"entry", "both", "entry+exit", "entry/exit"})].copy()
                else:
                    fb = fb[fb["Mistakes"].astype(str).apply(_is_entry_mistake_text)].copy()
            by_day30 = {d: g.reset_index(drop=True) for d, g in b30.groupby("date")}
            by_day1 = {d: g.reset_index(drop=True) for d, g in b1.groupby("date")}
            pos_rows: List[Dict[str, object]] = []
            for _, r in fb.iterrows():
                ts = pd.Timestamp(r["open_dt"])
                day = ts.date()
                side = str(r["side"])
                day30 = by_day30.get(day)
                day1 = by_day1.get(day)
                if day30 is None or day1 is None:
                    continue
                i30 = int(np.searchsorted(day30["timestamp"].to_numpy(), np.datetime64(ts), side="right") - 1)
                i1 = int(np.searchsorted(day1["timestamp"].to_numpy(), np.datetime64(ts), side="right") - 1)
                if i30 < 0 or i1 < 0:
                    continue
                fr = _feature_row(day30, day1, i30, i1, side, args.tick_size)
                if fr is not None:
                    pos_rows.append(fr)
            if pos_rows:
                pos_df = pd.DataFrame(pos_rows)
                for c in feature_cols:
                    if c not in pos_df.columns:
                        pos_df[c] = np.nan
                neg_pool = train[train["setup_valid"].astype(str).str.lower() == "yes"].copy()
                if len(neg_pool):
                    n_neg = min(len(neg_pool), max(len(pos_df) * 3, 40))
                    neg_df = neg_pool.sample(n=n_neg, random_state=42, replace=(len(neg_pool) < n_neg))
                    mistake_model = _fit_mistake_model(pos_df[feature_cols], neg_df[feature_cols], feature_cols)

    test_days = sorted(d for d in b30["date"].unique() if str(pd.Period(d, freq="D"))[:7] == args.test_month)
    by_day30 = {d: g.reset_index(drop=True) for d, g in b30.groupby("date")}
    by_day1 = {d: g.reset_index(drop=True) for d, g in b1.groupby("date")}

    trades: List[Dict[str, object]] = []
    for day in test_days:
        day30 = by_day30.get(day)
        day1 = by_day1.get(day)
        if day30 is None or day1 is None:
            continue
        entries = day30[
            (day30["timestamp"].dt.strftime("%H:%M:%S") >= args.entry_start)
            & (day30["timestamp"].dt.strftime("%H:%M:%S") <= args.entry_end)
        ].copy()
        if int(args.sample_every_n_bars) > 1 and len(entries):
            entries = entries.iloc[:: int(args.sample_every_n_bars)].copy()
        if entries.empty:
            continue

        chosen = 0
        in_trade_until: Optional[pd.Timestamp] = None
        last_entry_ts: Optional[pd.Timestamp] = None
        min_spacing = pd.Timedelta(minutes=args.min_spacing_minutes)
        for _, r30 in entries.iterrows():
            t = pd.Timestamp(r30["timestamp"])
            if in_trade_until is not None and t <= in_trade_until:
                continue
            if chosen >= args.max_trades_per_day:
                break
            if last_entry_ts is not None and (t - last_entry_ts) < min_spacing:
                continue

            i30 = int(day30[day30["timestamp"] <= t].index[-1])
            b1_before = day1[day1["timestamp"] <= t]
            if b1_before.empty:
                continue
            i1 = int(b1_before.index[-1])

            candidates = []
            for side in ("long", "short"):
                fr = _feature_row(day30, day1, i30, i1, side, args.tick_size)
                if fr is None:
                    continue
                if float(fr.get("close_break_other_side", 0.0)) > 0.0:
                    continue
                if float(fr.get("first_break_seen", 0.0)) < 1.0:
                    continue

                X = pd.DataFrame([fr])[feature_cols]
                p_valid = float(m_valid.predict_proba(X)[0, 1])
                p_long = float(m_dir.predict_proba(X)[0, 1])
                p_win = float(m_win.predict_proba(X)[0, 1])
                pred_pnl = float(m_pnl.predict(X)[0])
                p_mistake = float(mistake_model.predict_proba(X)[0, 1]) if mistake_model is not None else 0.0

                side_conf = p_long if side == "long" else (1.0 - p_long)
                if side_conf < 0.52:
                    continue

                score = (
                    0.45 * p_valid
                    + 0.25 * p_win
                    + 0.15 * _sigmoid_scaled(pred_pnl)
                    + 0.15 * float(fr.get("pattern_soft_score", 0.0))
                )

                mins = _minutes_from_open(t)
                if mins < 6.0:
                    early_penalty = 0.70 + min(0.30, 0.05 * mins)
                    score *= early_penalty

                if float(fr.get("entry_before_rebreak", 1.0)) < 1.0:
                    score *= 0.95
                if mistake_model is not None:
                    score *= max(0.25, 1.0 - float(args.mistake_penalty_weight) * p_mistake)

                fr.update(
                    {
                        "p_valid": p_valid,
                        "p_win": p_win,
                        "p_long": p_long,
                        "pred_pnl": pred_pnl,
                        "p_mistake": p_mistake,
                        "side_conf": side_conf,
                        "score": float(score),
                    }
                )
                candidates.append(fr)

            if not candidates:
                continue

            best = sorted(candidates, key=lambda x: x["score"], reverse=True)[0]
            if best["p_valid"] < args.min_valid_prob:
                continue
            if best["p_win"] < args.min_win_prob:
                continue
            if float(best.get("pattern_soft_score", 0.0)) < float(args.min_pattern_score):
                continue
            min_score = args.min_score + (0.04 if chosen >= 1 else 0.0)
            if best["score"] < min_score:
                continue

            side = best["side"]
            entry_price = float(best["entry_price"])
            pivot = float(best["pivot_level"]) if not np.isnan(best["pivot_level"]) else (entry_price - 20 if side == "long" else entry_price + 20)
            exit_ts, exit_price, exit_reason, pnl_points, avg_entry_effective, adds_taken = _simulate_trade(
                day30,
                day1,
                t,
                side,
                entry_price,
                pivot,
                args.force_exit,
                enable_scale_in=bool(args.enable_scale_in),
                max_adds=int(args.max_adds),
                add_size=float(args.add_size),
                scale_in_min_profit_mult=float(args.scale_in_min_profit_mult),
                scale_in_close_in_side_min=float(args.scale_in_close_in_side_min),
                scale_in_body_ratio_min=float(args.scale_in_body_ratio_min),
                scale_in_cooldown_bars=int(args.scale_in_cooldown_bars),
            )
            pnl_dollars = pnl_points * args.point_value
            in_trade_until = exit_ts
            last_entry_ts = t
            chosen += 1

            trades.append(
                {
                    "date": str(day),
                    "entry_ts": t,
                    "exit_ts": exit_ts,
                    "side": side,
                    "entry_price": entry_price,
                    "avg_entry_effective": avg_entry_effective,
                    "exit_price": exit_price,
                    "pivot_level": pivot,
                    "p_valid": best["p_valid"],
                    "p_win": best["p_win"],
                    "p_long": best["p_long"],
                    "score": best["score"],
                    "pred_pnl": best["pred_pnl"],
                    "p_mistake": best.get("p_mistake", np.nan),
                    "pattern_soft_score": best.get("pattern_soft_score", np.nan),
                    "exit_reason": exit_reason,
                    "adds_taken": int(adds_taken),
                    "pnl_points": pnl_points,
                    "pnl_dollars": pnl_dollars,
                }
            )

    trades_df = pd.DataFrame(trades).sort_values("entry_ts").reset_index(drop=True) if trades else pd.DataFrame()
    out_trades = os.path.join(args.out_dir, f"oos_{args.test_month.replace('-', '_')}_trades_ml_first.csv")
    out_report = os.path.join(args.out_dir, f"oos_{args.test_month.replace('-', '_')}_report_ml_first.json")
    trades_df.to_csv(out_trades, index=False)

    if len(trades_df):
        wins = trades_df["pnl_dollars"] > 0
        summary = {
            "version": "ml_first",
            "test_month": args.test_month,
            "days_tested": len(test_days),
            "trades": int(len(trades_df)),
            "total_pnl_dollars": float(trades_df["pnl_dollars"].sum()),
            "avg_pnl_dollars": float(trades_df["pnl_dollars"].mean()),
            "winrate": float(wins.mean()),
            "max_win": float(trades_df["pnl_dollars"].max()),
            "max_loss": float(trades_df["pnl_dollars"].min()),
            "exit_reasons": trades_df["exit_reason"].value_counts().to_dict(),
            "params": {
                "entry_window": [args.entry_start, args.entry_end],
                "force_exit": args.force_exit,
                "max_trades_per_day": args.max_trades_per_day,
                "min_spacing_minutes": args.min_spacing_minutes,
                "min_valid_prob": args.min_valid_prob,
                "min_win_prob": args.min_win_prob,
                "min_score": args.min_score,
                "min_pattern_score": args.min_pattern_score,
                "mistake_feedback_csv": args.mistake_feedback_csv,
                "mistake_penalty_weight": args.mistake_penalty_weight,
                "model_family_requested": args.model_family,
                "model_family_used": model_family_used,
                "xgb_import_error": XGB_IMPORT_ERROR,
                "enable_scale_in": bool(args.enable_scale_in),
                "max_adds": int(args.max_adds),
                "add_size": float(args.add_size),
                "scale_in_min_profit_mult": float(args.scale_in_min_profit_mult),
                "scale_in_close_in_side_min": float(args.scale_in_close_in_side_min),
                "scale_in_body_ratio_min": float(args.scale_in_body_ratio_min),
                "scale_in_cooldown_bars": int(args.scale_in_cooldown_bars),
            },
        }
    else:
        summary = {
            "version": "ml_first",
            "test_month": args.test_month,
            "days_tested": len(test_days),
            "trades": 0,
            "total_pnl_dollars": 0.0,
            "avg_pnl_dollars": 0.0,
            "winrate": 0.0,
            "exit_reasons": {},
            "params": {
                "model_family_requested": args.model_family,
                "model_family_used": model_family_used,
                "xgb_import_error": XGB_IMPORT_ERROR,
            },
        }

    with open(out_report, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Wrote {out_trades}")
    print(f"Wrote {out_report}")


if __name__ == "__main__":
    main()
