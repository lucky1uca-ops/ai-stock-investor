"""
5m + optional 1m intraday context (Yahoo) — VWAP proxy, OR, gap, RVOL proxy. No L2/tape.
"""
from __future__ import annotations

from typing import Any

import pandas as pd
import yfinance as yf


def fetch_intraday_5m(symbol: str, days: int = 5) -> pd.DataFrame:
    sym = symbol.upper().strip()
    if not sym:
        return pd.DataFrame()
    try:
        df = yf.Ticker(sym).history(period=f"{max(1, days)}d", interval="5m", auto_adjust=True)
        return df if isinstance(df, pd.DataFrame) else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


def fetch_intraday_1m(symbol: str, days: int = 5) -> pd.DataFrame:
    """1m bars (Yahoo limits ~7d recent; may be empty off-hours)."""
    sym = symbol.upper().strip()
    if not sym:
        return pd.DataFrame()
    try:
        df = yf.Ticker(sym).history(period=f"{max(1, min(days, 7))}d", interval="1m", auto_adjust=True)
        return df if isinstance(df, pd.DataFrame) else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


def summarize_intraday_5m(df: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {"bars": len(df)}
    if df.empty or "Close" not in df.columns:
        out["note"] = "No 5m data (symbol or market hours)."
        return out
    c = df["Close"]
    h = df["High"]
    l = df["Low"]
    v = df["Volume"] if "Volume" in df.columns else pd.Series(1.0, index=df.index)
    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0 if all(x in df.columns for x in ("High", "Low", "Close")) else c
    w = tp * v
    cum_v = v.cumsum().replace(0, float("nan"))
    vw = w.cumsum() / cum_v
    last_vw = float(vw.iloc[-1]) if pd.notna(vw.iloc[-1]) else float(c.iloc[-1])
    last_c = float(c.iloc[-1])
    # Opening range: first 6 bars of most recent session (approx first 30 min)
    tail = min(78, len(df))  # ~1 session of 5m bars
    segment = df.iloc[-tail:]
    if len(segment) >= 6:
        first6 = segment.iloc[:6]
        or_h = float(first6["High"].max())
        or_l = float(first6["Low"].min())
        out["opening_range_high"] = round(or_h, 4)
        out["opening_range_low"] = round(or_l, 4)
    # Last session only: first 3 bars ≈ 15m opening range (5m × 3)
    if len(df) >= 3:
        last_d = df.index[-1]
        d0 = last_d.date() if hasattr(last_d, "date") else last_d
        try:
            mask = [((xi.date() if hasattr(xi, "date") else xi) == d0) for xi in df.index]
            day_df = df.loc[mask]
        except Exception:
            day_df = df.iloc[-40:]
        if len(day_df) >= 3:
            f3 = day_df.iloc[:3]
            out["opening_range_15m_high"] = round(float(f3["High"].max()), 4)
            out["opening_range_15m_low"] = round(float(f3["Low"].min()), 4)
        # Gap vs prior session close, HOD/LOD, RVOL proxy (last session vs avg prior in window)
        try:
            day_ids = pd.Series([pd.Timestamp(x).normalize().date() for x in df.index], index=df.index)
            uniq_days = list(dict.fromkeys(day_ids.tolist()))
            if len(uniq_days) >= 2 and "Open" in df.columns:
                last_d = uniq_days[-1]
                prev_d = uniq_days[-2]
                prev_df = df.loc[day_ids == prev_d]
                day_last = df.loc[day_ids == last_d]
                if len(prev_df) and len(day_last):
                    prev_close = float(prev_df["Close"].iloc[-1])
                    open_px = float(day_last["Open"].iloc[0])
                    out["prior_session_close"] = round(prev_close, 4)
                    out["last_session_open"] = round(open_px, 4)
                    out["gap_pct_vs_prior_close"] = round((open_px / prev_close - 1.0) * 100.0, 3) if prev_close else 0.0
                    out["last_session_high"] = round(float(day_last["High"].max()), 4)
                    out["last_session_low"] = round(float(day_last["Low"].min()), 4)
                    out["last_session_range_pct"] = round(
                        (float(day_last["High"].max()) / max(1e-9, float(day_last["Low"].min())) - 1.0) * 100.0,
                        3,
                    )
                    vt = float(day_last["Volume"].sum()) if "Volume" in day_last.columns else 0.0
                    sub = df.loc[day_ids != last_d]
                    if "Volume" in sub.columns and len(sub) > 0:
                        dsub = day_ids.loc[sub.index]
                        daily = sub.groupby(dsub)["Volume"].sum()
                        avg_prior = float(daily.mean()) if len(daily) else 0.0
                        if vt > 0 and avg_prior > 0:
                            out["rvol_vs_prior_days"] = round(vt / avg_prior, 3)
        except Exception:
            pass
    out["vwap_session_proxy"] = round(last_vw, 4)
    out["last_vs_vwap_pct"] = round((last_c / last_vw - 1.0) * 100.0, 3) if last_vw else 0.0
    out["note"] = "5m VWAP is cumulative in window — align with your platform’s session VWAP for execution."
    return out


def summarize_intraday_1m(df: pd.DataFrame) -> dict[str, Any]:
    """Last-bar 1m stats (Yahoo); complements 5m session view."""
    out: dict[str, Any] = {}
    if df is None or df.empty or "Close" not in df.columns:
        out["note_1m"] = "No 1m data."
        return out
    out["bars_1m"] = len(df)
    c = df["Close"]
    last_c = float(c.iloc[-1])
    out["last_1m_close"] = round(last_c, 4)
    if len(c) >= 2:
        prev_c = float(c.iloc[-2])
        out["last_1m_return_pct"] = round((last_c / prev_c - 1.0) * 100.0, 4)
    # Micro opening range: first 5 one-minute bars of last calendar day in series
    try:
        day_ids = pd.Series([pd.Timestamp(x).normalize().date() for x in df.index], index=df.index)
        last_d = day_ids.iloc[-1]
        ddf = df.loc[day_ids == last_d]
        if len(ddf) >= 5:
            f5 = ddf.iloc[:5]
            out["or5_1m_high"] = round(float(f5["High"].max()), 4)
            out["or5_1m_low"] = round(float(f5["Low"].min()), 4)
    except Exception:
        pass
    out["note_1m"] = "1m is Yahoo-limited; use broker tape for execution."
    return out


__all__ = [
    "fetch_intraday_5m",
    "fetch_intraday_1m",
    "summarize_intraday_5m",
    "summarize_intraday_1m",
]
