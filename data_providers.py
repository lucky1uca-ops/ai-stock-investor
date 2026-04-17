"""
Unified OHLCV fetch: Yahoo daily (default); optional Alpaca/Polygon when keys + package exist.
"""
from __future__ import annotations

import os
from typing import Any

import pandas as pd
import yfinance as yf

from intraday_context import fetch_intraday_5m

try:
    import alpaca_trade_api as tradeapi

    _HAS_ALPACA = True
except ImportError:
    tradeapi = None
    _HAS_ALPACA = False


def fetch_daily_yahoo(symbol: str, period: str) -> pd.DataFrame:
    sym = symbol.upper().strip()
    if not sym:
        return pd.DataFrame()
    try:
        return yf.Ticker(sym).history(period=period, auto_adjust=True)
    except Exception:
        return pd.DataFrame()


def fetch_daily_polygon(symbol: str, days: int) -> pd.DataFrame:
    key = os.environ.get("POLYGON_API_KEY", "").strip()
    if not key:
        return pd.DataFrame()
    try:
        import requests

        sym = symbol.upper().strip()
        to = pd.Timestamp.utcnow().strftime("%Y-%m-%d")
        from_ = (pd.Timestamp.utcnow() - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
        url = f"https://api.polygon.io/v2/aggs/ticker/{sym}/range/1/day/{from_}/{to}"
        r = requests.get(url, params={"adjusted": "true", "sort": "asc", "limit": 50000, "apiKey": key}, timeout=15)
        r.raise_for_status()
        j = r.json()
        res = j.get("results") or []
        if not res:
            return pd.DataFrame()
        rows = []
        for bar in res:
            rows.append(
                {
                    "Open": bar.get("o"),
                    "High": bar.get("h"),
                    "Low": bar.get("l"),
                    "Close": bar.get("c"),
                    "Volume": bar.get("v", 0),
                }
            )
        df = pd.DataFrame(rows)
        df.index = pd.to_datetime([pd.Timestamp.fromtimestamp(r["t"] / 1000.0, tz="UTC") for r in res])
        return df
    except Exception:
        return pd.DataFrame()


def fetch_daily_best(symbol: str, period: str) -> tuple[pd.DataFrame, str]:
    """
    Returns (df, source_label). Polygon daily used if key and enough history; else Yahoo.
    """
    days_map = {"1d": 2, "3d": 5, "5d": 7, "7d": 10, "14d": 20, "1mo": 35, "3mo": 100, "6mo": 200, "1y": 400, "max": 20000}
    days = days_map.get(period, 200)
    if os.environ.get("POLYGON_API_KEY"):
        pg = fetch_daily_polygon(symbol, days=min(days, 730))
        if not pg.empty and len(pg) > 20:
            return pg, "polygon"
    y = fetch_daily_yahoo(symbol, period)
    return y, "yahoo"


__all__ = ["fetch_daily_yahoo", "fetch_daily_polygon", "fetch_daily_best", "fetch_intraday_5m"]
