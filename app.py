"""AI Stock Investor — Streamlit dashboard (paper + optional Alpaca live)."""
from __future__ import annotations

import html
import json
import math
from dataclasses import replace
import os
from email.utils import parsedate_to_datetime
import urllib.parse
import xml.etree.ElementTree as ET
import time
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pytz
import requests
import streamlit as st
import ta
import yfinance as yf

try:
    from streamlit_autorefresh import st_autorefresh

    HAS_AUTOREFRESH = True
except ImportError:
    HAS_AUTOREFRESH = False
    st_autorefresh = None  # type: ignore[misc, assignment]

try:
    import alpaca_trade_api as tradeapi

    ALPACA_AVAILABLE = True
except ImportError:
    ALPACA_AVAILABLE = False
    tradeapi = None  # type: ignore[misc, assignment]

from auth_security import (
    auth_dependencies_ok,
    current_user,
    get_auth_cookie_manager,
    is_auth_disabled_by_env,
    is_auth_required,
    load_user_record,
    logout,
    persistent_cookie_supported,
    render_login_screen,
    restore_session_from_cookie,
    signing_secret_configured,
    update_password_for_user,
    verify_totp,
)
from password_policy import password_policy_summary
from research_extras import (
    fetch_analyst_snapshot,
    fetch_macro_context,
    figure_pro_chart,
    list_active_alerts,
    load_alerts,
    mtf_snapshot,
    pattern_and_structure_notes,
    save_alerts,
)
from disciplined_trader_framework import TWELVE_PILLARS_MARKDOWN, disciplined_trader_layer_score
from hype_trader_brain import hype_daytrading_layer_score
from price_action_brain import institutional_checklist_score
from professional_signal_report import PRO_DISCLAIMER_SHORT, build_professional_report
from pro_stack_integrations import (
    DEPLOY_NOTES,
    detect_status,
    format_snapshot_for_ui,
    professional_snapshot,
)
from smart_signals import fetch_weekly_history, trend_spider_layer_score
from backtest_metrics import enrich_trade_returns
from elite_max_stack import (
    ELITE_CEILING_NOTE,
    beta_vs_benchmark,
    correlation_matrix,
    get_elite_manifest,
    kelly_criterion,
    monte_carlo_bootstrap_returns,
    risk_position_shares,
)
from risk_engine import limits_from_brain, paper_buy_allowed
from signal_audit import append_signal_audit
from intraday_context import (
    fetch_intraday_1m,
    fetch_intraday_5m,
    summarize_intraday_1m,
    summarize_intraday_5m,
)
from upgrade_hub import (
    MANIFEST_MARKDOWN,
    PRO_DAY_TRADER_SHOPPING_LIST,
    env_status,
    env_status_display_rows,
)

# -----------------------------------------------------------------------------
# Paths & persistence
# -----------------------------------------------------------------------------

APP_DIR = Path(__file__).resolve().parent
BRAIN_CONFIG_LOCAL_PATH = APP_DIR / "brain_config.json"
STATE_PATH = APP_DIR / "paper_state.json"
EQUITY_HISTORY_PATH = APP_DIR / "equity_history.json"
SIGNAL_LOG_PATH = APP_DIR / "signals_log.csv"

STARTING_BALANCE = 5000.0
# Prediction engine id (bump when logic changes). Shown in UI — not a "model version" from training.
BRAIN_ENGINE_ID = "ensemble-v15-max-analytics"
AUTO_REFRESH_MS = 60_000  # 1 minute — refetches data after cache TTL, reruns signals
NEWS_REQUEST_TIMEOUT = 10
HTTP_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; AIStockInvestor/1.0)"}

# Plotly: no scroll-wheel zoom inside chart (TradingView-style: pan uses toolbar)
PLOTLY_CHART_CONFIG: dict[str, Any] = {
    "scrollZoom": False,
    "displayModeBar": True,
    "displaylogo": False,
    # No pan/drag on chart (trackpad slide won’t move the plot); use zoom box + reset if needed.
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "pan2d"],
    # false = double-click on the chart (including date axis) does not reset/zoom-jump the view
    "doubleClick": False,
}

# TradingView-inspired palette
TV_BG = "#131722"
TV_PANEL = "#1e222d"
TV_TEXT = "#d1d4dc"
TV_MUTED = "#787b86"
TV_GREEN = "#089981"
TV_RED = "#f23645"
TV_GRID = "#2a2e39"
TV_ACCENT = "#2962ff"

PERSIST_KEYS = frozenset(
    {
        "paper_balance",
        "paper_holdings",
        "watchlist",
        "target_daily_gain",
        "_equity_anchor_date",
        "_equity_anchor_value",
    }
)

TRUSTED_SOURCES: frozenset[str] = frozenset(
    {
        "Reuters",
        "AP News",
        "CNBC",
        "Bloomberg",
        "MarketWatch",
        "Barron's",
        "WSJ",
        "Yahoo Finance",
        "Financial Times",
        "Business Insider",
        "Forbes",
    }
)

TIMEFRAME_MAP: dict[str, str] = {
    "1D": "1d",
    "3D": "3d",
    "1W": "7d",
    "2W": "14d",
    "1M": "1mo",
    "3M": "3mo",
    "6M": "6mo",
    "1Y": "1y",
    "All": "max",
}

# Large-cap / liquid US symbols merged with your watchlist for "Stock of the day" scans (not the full market).
SCAN_UNIVERSE_POOL: tuple[str, ...] = (
    "AAPL",
    "MSFT",
    "NVDA",
    "GOOGL",
    "AMZN",
    "META",
    "TSLA",
    "AVGO",
    "JPM",
    "V",
    "UNH",
    "JNJ",
    "WMT",
    "XOM",
    "LLY",
    "MA",
    "PG",
    "HD",
    "MRK",
    "COST",
    "ABBV",
    "PEP",
    "KO",
    "BAC",
    "CRM",
    "AMD",
    "NFLX",
    "DIS",
    "INTC",
    "CSCO",
    "ADBE",
    "QCOM",
    "TMO",
    "IBM",
    "GE",
    "CAT",
    "GS",
    "AXP",
    "UBER",
    "PYPL",
    "SQ",
    "SHOP",
)

# Titles containing these (case-insensitive) rank as "breaking" for the news caption.
NEWS_BREAKING_KEYWORDS: frozenset[str] = frozenset(
    {
        "earnings",
        "eps",
        "guidance",
        "revenue",
        "fda",
        "approval",
        "merger",
        "acquisition",
        "buyout",
        "downgrade",
        "upgrade",
        "analyst",
        "halt",
        "trading halt",
        "sec investigation",
        "lawsuit",
        "bankruptcy",
        "recall",
        "ceo",
        "cfo",
        "resign",
        "beat estimates",
        "miss estimates",
        "dividend",
        "stock split",
        "offering",
        "warning",
        "investigation",
        "breaking",
        "urgent",
    }
)

DEFAULT_SESSION: dict[str, Any] = {
    "paper_balance": STARTING_BALANCE,
    "paper_holdings": {},
    "watchlist": ["AAPL", "MSFT", "NVDA", "GOOGL"],
    "daily_pnl": 0.0,
    "weekly_pnl": 0.0,
    "monthly_pnl": 0.0,
    "yearly_pnl": 0.0,
    "all_time_pnl": 0.0,
    "last_update": datetime.now().date(),
    "target_daily_gain": 2.0,
    "live_trading_active": False,
    "broker_connected": False,
    "broker_api": None,
    "broker_cash": 0.0,
    "broker_buying_power": 0.0,
    "selected_tf": "1M",
    "chart_style": "candles",
    "auto_paper_trades": True,
    "_equity_anchor_date": None,
    "_equity_anchor_value": None,
    "_state_loaded": False,
    "auto_refresh_5m": True,
    "brain_config_url": "",
    "_brain_refresh_key": 0,
    "theme_dark": True,
    "max_paper_positions": 8,
    "live_min_confidence": 74,
    "live_max_orders_per_day": 6,
    "live_cooldown_minutes": 45,
    "live_max_position_pct_bp": 0.12,
    "_live_day": None,
    "_live_orders_today": 0,
    "_live_cooldown": {},
    "sod_target_pct": 1.5,
    "sod_universe": "watchlist_plus_pool",
}

_http_session: requests.Session | None = None


def _session() -> requests.Session:
    global _http_session
    if _http_session is None:
        _http_session = requests.Session()
        _http_session.headers.update(HTTP_HEADERS)
    return _http_session


def load_paper_state_from_disk() -> None:
    if not STATE_PATH.exists():
        return
    try:
        raw = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        for key in PERSIST_KEYS:
            if key in raw:
                st.session_state[key] = raw[key]
        if st.session_state.get("_equity_anchor_date"):
            st.session_state["_equity_anchor_date"] = str(st.session_state["_equity_anchor_date"])
    except (json.JSONDecodeError, OSError):
        pass


def save_paper_state_to_disk() -> None:
    try:
        payload = {k: st.session_state.get(k) for k in PERSIST_KEYS if k in st.session_state}
        if payload.get("_equity_anchor_date") is not None:
            payload["_equity_anchor_date"] = str(payload["_equity_anchor_date"])
        STATE_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except OSError:
        pass


def load_equity_history() -> list[dict[str, Any]]:
    if not EQUITY_HISTORY_PATH.exists():
        return []
    try:
        return json.loads(EQUITY_HISTORY_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []


def append_equity_point(total_value: float, max_points: int = 120) -> None:
    today = date.today().isoformat()
    hist = load_equity_history()
    if hist and hist[-1].get("d") == today:
        hist[-1] = {"d": today, "v": round(total_value, 2)}
    else:
        hist.append({"d": today, "v": round(total_value, 2)})
    hist = hist[-max_points:]
    try:
        EQUITY_HISTORY_PATH.write_text(json.dumps(hist, indent=2), encoding="utf-8")
    except OSError:
        pass


def log_signal_row(
    symbol: str, verdict: str, confidence: int, price: float, reasons: list[str]
) -> None:
    row = {
        "timestamp": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "symbol": symbol,
        "verdict": verdict,
        "confidence": confidence,
        "price": round(price, 4),
        "reasons": " | ".join(reasons[:6]),
    }
    try:
        df = pd.DataFrame([row])
        header = not SIGNAL_LOG_PATH.exists()
        df.to_csv(SIGNAL_LOG_PATH, mode="a", index=False, header=header)
    except OSError:
        pass
    append_signal_audit(
        {
            "engine": BRAIN_ENGINE_ID,
            "symbol": symbol,
            "verdict": verdict,
            "confidence": confidence,
            "price": round(price, 4),
            "reasons": reasons[:16],
        }
    )


# -----------------------------------------------------------------------------
# Market data
# -----------------------------------------------------------------------------


@st.cache_data(ttl=120, show_spinner=False)
def _intraday_session_summary(symbol: str, include_1m: bool = False) -> dict[str, Any]:
    sym = symbol.upper().strip()
    if not sym:
        return {}
    df = fetch_intraday_5m(sym, days=5)
    out = summarize_intraday_5m(df)
    if include_1m:
        d1 = fetch_intraday_1m(sym, days=5)
        out.update(summarize_intraday_1m(d1))
    return out


@st.cache_data(ttl=60, show_spinner=False)
def fetch_history(symbol: str, period: str) -> pd.DataFrame:
    sym = symbol.upper().strip()
    if not sym:
        return pd.DataFrame()
    return yf.Ticker(sym).history(period=period, auto_adjust=True)


@st.cache_data(ttl=900, show_spinner=False)
def fetch_company_name(symbol: str) -> str:
    sym = symbol.upper().strip()
    if not sym:
        return ""
    try:
        info = yf.Ticker(sym).info or {}
        return str(info.get("longName") or info.get("shortName") or sym)
    except Exception:
        return sym


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_fundamentals(symbol: str) -> dict[str, Any]:
    sym = symbol.upper().strip()
    out: dict[str, Any] = {}
    if not sym:
        return out
    try:
        info = yf.Ticker(sym).info or {}
        cap = info.get("marketCap")
        if cap and isinstance(cap, (int, float)):
            if cap >= 1e12:
                out["Market cap"] = f"${cap / 1e12:.2f}T"
            elif cap >= 1e9:
                out["Market cap"] = f"${cap / 1e9:.2f}B"
            else:
                out["Market cap"] = f"${cap / 1e6:.1f}M"
        pe = info.get("trailingPE") or info.get("forwardPE")
        if pe and isinstance(pe, (int, float)):
            out["P/E (trail/fwd)"] = f"{pe:.1f}"
        for label, key in [
            ("Sector", "sector"),
            ("Industry", "industry"),
            ("52W high", "fiftyTwoWeekHigh"),
            ("52W low", "fiftyTwoWeekLow"),
            ("Beta", "beta"),
            ("Avg volume (10d)", "averageVolume10days"),
        ]:
            v = info.get(key)
            if v is not None and v != "":
                if isinstance(v, float):
                    out[label] = f"{v:,.2f}" if v > 100 else f"{v:.2f}"
                else:
                    out[label] = str(v)
        dy = info.get("dividendYield")
        if dy is not None and isinstance(dy, (int, float)) and dy > 0:
            out["Div yield"] = f"{100 * float(dy):.2f}%"
        et = info.get("earningsTimestamp") or info.get("earningsTimestampStart")
        if et is not None:
            try:
                if isinstance(et, (int, float)):
                    out["Next earnings"] = datetime.utcfromtimestamp(int(et)).strftime("%Y-%m-%d")
                else:
                    out["Next earnings"] = str(et)[:16]
            except (OSError, OverflowError, ValueError, TypeError):
                pass
        sh = info.get("shortPercentOfFloat") or info.get("shortRatio")
        if sh is not None and isinstance(sh, (int, float)):
            out["Short % float"] = f"{100 * float(sh):.1f}%" if float(sh) < 1 else f"{float(sh):.1f}%"
        ev = info.get("enterpriseToEbitda")
        if ev is not None and isinstance(ev, (int, float)):
            out["EV/EBITDA"] = f"{float(ev):.1f}"
    except Exception:
        pass
    return out


def period_return_pct(df: pd.DataFrame) -> float | None:
    """Total return from first to last close in the loaded window (matches chart range)."""
    if df is None or df.empty or "Close" not in df.columns:
        return None
    if len(df) < 1:
        return None
    a, b = float(df["Close"].iloc[0]), float(df["Close"].iloc[-1])
    if a <= 0:
        return None
    return (b / a - 1.0) * 100.0


def benchmark_vs_spy(symbol: str, tf_key: str) -> tuple[float | None, float | None]:
    if tf_key not in TIMEFRAME_MAP:
        return None, None
    period = TIMEFRAME_MAP[tf_key]
    sym_df = fetch_history(symbol, period)
    spy_df = fetch_history("SPY", period)
    if sym_df.empty or spy_df.empty or len(sym_df) < 2 or len(spy_df) < 2:
        return None, None
    try:
        s0, s1 = float(sym_df["Close"].iloc[0]), float(sym_df["Close"].iloc[-1])
        p0, p1 = float(spy_df["Close"].iloc[0]), float(spy_df["Close"].iloc[-1])
        return (s1 / s0 - 1) * 100, (p1 / p0 - 1) * 100
    except Exception:
        return None, None


@st.cache_data(ttl=120, show_spinner=False)
def fetch_vix_skew() -> float:
    """VIX % change vs prior close (risk tone). Cached ~2m."""
    try:
        v = yf.Ticker("^VIX").history(period="5d")
        if len(v) < 2:
            return 0.0
        return float((v["Close"].iloc[-1] / v["Close"].iloc[-2] - 1) * 100)
    except Exception:
        return 0.0


def _title_is_breaking(title: str) -> bool:
    t = title.lower()
    return any(k in t for k in NEWS_BREAKING_KEYWORDS)


@st.cache_data(ttl=120, show_spinner=False)
def get_stock_news_cached(symbol: str, company_name: str, max_results: int) -> list[dict[str, Any]]:
    """RSS articles: trusted first, sorted by breaking keywords then recency."""
    query = f"{symbol.upper()} stock"
    if company_name and company_name.upper() != symbol.upper():
        query = f'"{company_name}" stock'

    url = f"https://news.google.com/rss/search?q={urllib.parse.quote(query)}&hl=en-US&gl=US&ceid=US:en"
    response = _session().get(url, timeout=NEWS_REQUEST_TIMEOUT)
    response.raise_for_status()

    root = ET.fromstring(response.content)
    items = root.findall(".//item")

    trusted_rows: list[dict[str, Any]] = []
    other_rows: list[dict[str, Any]] = []

    for item in items:
        link = (item.findtext("link", default="") or "").strip()
        title_full = (item.findtext("title", default="") or "").strip()
        pub_raw = (item.findtext("pubDate", default="") or "").strip()
        ts = 0.0
        if pub_raw:
            try:
                ts = parsedate_to_datetime(pub_raw).timestamp()
            except (TypeError, ValueError, OverflowError):
                ts = 0.0

        if " - " in title_full:
            title, source = title_full.rsplit(" - ", 1)
            source = clean_source_name(source)
        else:
            title = title_full
            source = "Unknown"

        if not title or not link:
            continue

        br = _title_is_breaking(title)
        row = {
            "title": title,
            "link": link,
            "source": source,
            "breaking": br,
            "trusted": source in TRUSTED_SOURCES,
            "ts": ts,
        }
        if source in TRUSTED_SOURCES:
            trusted_rows.append(row)
        else:
            other_rows.append(row)

    pool = trusted_rows if trusted_rows else other_rows

    def sort_key(r: dict[str, Any]) -> tuple[int, int, float]:
        return (0 if r.get("breaking") else 1, 0 if r.get("trusted") else 1, -r.get("ts", 0.0))

    pool.sort(key=sort_key)
    return pool[:max_results]


def get_stock_news_rich(symbol: str, company_name: str | None, max_results: int = 15) -> list[dict[str, Any]]:
    cname = company_name or symbol
    return get_stock_news_cached(symbol.upper().strip(), cname, max(28, max_results))


def init_session_state() -> None:
    for key, value in DEFAULT_SESSION.items():
        if key not in st.session_state:
            st.session_state[key] = value
    if not st.session_state.get("_state_loaded"):
        load_paper_state_from_disk()
        st.session_state["_state_loaded"] = True
    # Coerce watchlist from disk (must be list of tickers, not a string).
    st.session_state.watchlist = _normalize_watchlist(st.session_state.get("watchlist"))


def is_market_open() -> bool:
    eastern = pytz.timezone("US/Eastern")
    now = datetime.now(eastern)
    if now.weekday() >= 5:
        return False
    market_open = now.replace(hour=9, minute=30, second=0, microsecond=0)
    market_close = now.replace(hour=16, minute=0, second=0, microsecond=0)
    return market_open <= now <= market_close


def connect_broker(
    broker_name: str, api_key: str, api_secret: str, *, live: bool = False
) -> tuple[Any, dict[str, Any] | str]:
    try:
        if broker_name != "Alpaca":
            return None, f"{broker_name} is not implemented in this app yet. Use Alpaca."

        if not ALPACA_AVAILABLE or tradeapi is None:
            return None, "alpaca_trade_api is not installed. Run: pip3 install alpaca-trade-api"

        base_url = "https://api.alpaca.markets" if live else "https://paper-api.alpaca.markets"
        api = tradeapi.REST(api_key, api_secret, base_url=base_url, api_version="v2")
        account = api.get_account()

        account_info = {
            "status": getattr(account, "status", "unknown"),
            "cash": float(getattr(account, "cash", 0) or 0),
            "buying_power": float(getattr(account, "buying_power", 0) or 0),
        }
        return api, account_info
    except Exception as e:
        return None, str(e)


def _broker_manual_sell_disabled() -> bool:
    return os.environ.get("BROKER_DISABLE_MANUAL_SELL", "").strip() in ("1", "true", "yes", "on")


def _broker_order_totp_required() -> bool:
    """If set, manual broker orders need a fresh 6-digit authenticator code."""
    return os.environ.get("BROKER_ORDER_TOTP", "").strip() in ("1", "true", "yes", "on")


def send_order(symbol: str, qty: int, side: str) -> tuple[bool, str]:
    try:
        api = st.session_state.get("broker_api")
        if api is None:
            return False, "No broker API connected."

        qty = int(qty)
        if qty <= 0:
            return False, "Quantity must be greater than 0."

        side_l = side.lower().strip()
        if side_l not in ("buy", "sell"):
            return False, "Side must be 'buy' or 'sell'."

        if side_l == "sell" and _broker_manual_sell_disabled():
            return False, "Sell orders from this app are disabled (BROKER_DISABLE_MANUAL_SELL)."

        order = api.submit_order(
            symbol=symbol.upper(),
            qty=qty,
            side=side_l,
            type="market",
            time_in_force="day",
        )

        order_id = getattr(order, "id", "submitted")
        return True, f"{side_l.upper()} order sent: {qty} shares of {symbol.upper()} | Order ID: {order_id}"
    except Exception as e:
        return False, f"Order failed: {e!s}"


def get_latest_price(symbol: str) -> float | None:
    data = fetch_history(symbol.upper().strip(), "1d")
    if data.empty:
        return None
    return float(data["Close"].iloc[-1])


def clean_source_name(source: str) -> str:
    if not source:
        return "Unknown"

    source = source.strip()

    if "Reuters" in source:
        return "Reuters"
    if "Bloomberg" in source:
        return "Bloomberg"
    if "CNBC" in source:
        return "CNBC"
    if "MarketWatch" in source:
        return "MarketWatch"
    if "Yahoo" in source:
        return "Yahoo Finance"
    if "Wall Street Journal" in source or source == "WSJ":
        return "WSJ"
    if "Barron" in source:
        return "Barron's"
    if "Financial Times" in source:
        return "Financial Times"
    if "Associated Press" in source or source == "AP News":
        return "AP News"
    if "Business Insider" in source:
        return "Business Insider"
    if "Forbes" in source:
        return "Forbes"

    return source


def get_stock_news(symbol: str, company_name: str | None = None, max_results: int = 5) -> list[tuple[str, str, str]]:
    cname = company_name or symbol
    rows = get_stock_news_cached(symbol.upper().strip(), cname, max(24, max_results))
    return [(str(r["title"]), str(r["link"]), str(r["source"])) for r in rows[:max_results]]


def get_10_key_indicators(hist_data: pd.DataFrame, current_price: float) -> dict[str, Any]:
    """Indicators use the same bars as the chart window (short windows omit slow studies)."""
    n = len(hist_data)
    if n < 5:
        return {}

    indicators: dict[str, Any] = {}

    close = hist_data["Close"]
    high = hist_data["High"]
    low = hist_data["Low"]
    volume = hist_data["Volume"]

    rsi_w = min(14, max(3, n - 2))
    if n >= rsi_w + 2:
        rsi = ta.momentum.RSIIndicator(close, window=rsi_w).rsi().iloc[-1]
        indicators["RSI"] = round(float(rsi), 1)

    if n >= 27:
        macd = ta.trend.MACD(close)
        m_line = macd.macd().iloc[-1]
        s_line = macd.macd_signal().iloc[-1]
        if pd.notna(m_line) and pd.notna(s_line):
            indicators["MACD"] = round(float(m_line), 3)
            indicators["MACD_Signal"] = round(float(s_line), 3)

    ma20w = min(20, max(3, n - 1))
    ma20 = close.rolling(ma20w).mean().iloc[-1]
    indicators["MA20"] = round(float(ma20), 2)

    ma50 = close.rolling(50).mean().iloc[-1] if n >= 50 else None
    indicators["MA50"] = round(float(ma50), 2) if ma50 is not None and pd.notna(ma50) else None

    ma200 = close.rolling(200).mean().iloc[-1] if n >= 200 else None
    indicators["MA200"] = round(float(ma200), 2) if ma200 is not None and pd.notna(ma200) else None

    current_vol = float(volume.iloc[-1])
    vol_w = min(20, max(3, n - 1))
    vol_ma = volume.rolling(vol_w).mean().iloc[-1]
    avg_vol = float(vol_ma) if pd.notna(vol_ma) else 0.0
    indicators["Volume"] = f"{current_vol:,.0f}"
    indicators["Avg_Volume_20"] = f"{avg_vol:,.0f}"
    indicators["Vol_Ratio"] = round(current_vol / avg_vol, 2) if avg_vol > 0 else 1.0

    if n >= 22:
        bb = ta.volatility.BollingerBands(close, window=min(20, n - 2), window_dev=2)
        bb_upper = bb.bollinger_hband().iloc[-1]
        bb_lower = bb.bollinger_lband().iloc[-1]
        band_range = bb_upper - bb_lower
        bb_position = ((current_price - bb_lower) / band_range * 100) if band_range > 0 else 50
        indicators["BB_Position"] = round(float(bb_position), 1)

    atr_w = min(14, max(3, n - 2))
    atr = ta.volatility.AverageTrueRange(high, low, close, window=atr_w)
    indicators["ATR"] = round(float(atr.average_true_range().iloc[-1]), 2)

    if n >= 18:
        stoch = ta.momentum.StochasticOscillator(high, low, close, window=14, smooth_window=3)
        indicators["Stochastic"] = round(float(stoch.stoch().iloc[-1]), 1)

    obv = ta.volume.OnBalanceVolumeIndicator(close, volume).on_balance_volume()
    obv_trend = "Up" if len(obv) >= 5 and obv.iloc[-1] > obv.iloc[-5] else "Down"
    indicators["OBV_Trend"] = obv_trend

    if n >= 30:
        adx_i = ta.trend.ADXIndicator(high, low, close, window=14)
        adx_v = adx_i.adx().iloc[-1]
        indicators["ADX"] = round(float(adx_v), 1) if pd.notna(adx_v) else None

    return indicators


def _pct_return(close: pd.Series, bars: int) -> float | None:
    if len(close) <= bars:
        return None
    a, b = float(close.iloc[-bars - 1]), float(close.iloc[-1])
    if a <= 0:
        return None
    return (b / a - 1) * 100


def _spy_outperformance_20d(hist_sym: pd.DataFrame) -> float | None:
    """Extra return vs SPY over ~20 common sessions (not guaranteed calendar days)."""
    if len(hist_sym) < 25:
        return None
    spy = fetch_history("SPY", "1y")
    if spy.empty or "Close" not in spy.columns:
        return None
    common = hist_sym.index.intersection(spy.index)
    if len(common) < 25:
        return None
    s = hist_sym.loc[common, "Close"].iloc[-21:]
    p = spy.loc[common, "Close"].iloc[-21:]
    rs = float(s.iloc[-1] / s.iloc[0] - 1) - float(p.iloc[-1] / p.iloc[0] - 1)
    return rs * 100


def _macd_hist_slope(close: pd.Series) -> float:
    macd = ta.trend.MACD(close)
    hist = macd.macd_diff()
    if len(hist) < 4 or pd.isna(hist.iloc[-1]):
        return 0.0
    return float(hist.iloc[-1] - hist.iloc[-3])


def _recent_bullish_macd_cross(close: pd.Series, lookback: int = 12) -> bool:
    """True if MACD crossed above signal within the last `lookback` bars."""
    macd = ta.trend.MACD(close)
    m = macd.macd()
    s = macd.macd_signal()
    if len(m) < lookback + 2:
        return False
    for i in range(1, min(lookback + 1, len(m))):
        try:
            if pd.isna(m.iloc[-i]) or pd.isna(s.iloc[-i]) or pd.isna(m.iloc[-i - 1]) or pd.isna(s.iloc[-i - 1]):
                continue
            if float(m.iloc[-i]) > float(s.iloc[-i]) and float(m.iloc[-i - 1]) <= float(s.iloc[-i - 1]):
                return True
        except (TypeError, ValueError, IndexError):
            continue
    return False


def _rsi_velocity(close: pd.Series, window: int = 14) -> float | None:
    """3-bar change in RSI — momentum of momentum."""
    rsi = ta.momentum.RSIIndicator(close, window=window).rsi()
    if len(rsi) < 4:
        return None
    a, b = rsi.iloc[-1], rsi.iloc[-4]
    if pd.isna(a) or pd.isna(b):
        return None
    return float(a - b)


def _pct_in_year_range(hist_data: pd.DataFrame, price: float) -> float | None:
    """0–100: where price sits between high/low of the **selected chart window** (not always 52 weeks)."""
    if hist_data.empty or len(hist_data) < 5:
        return None
    hi = float(hist_data["High"].max())
    lo = float(hist_data["Low"].min())
    if hi <= lo or price <= 0:
        return None
    return (price - lo) / (hi - lo) * 100.0


def _bb_width_percentile(close: pd.Series, lookback: int = 120) -> float | None:
    """Approximate percentile of current Bollinger bandwidth vs trailing window (low = squeeze)."""
    if len(close) < 40:
        return None
    bb = ta.volatility.BollingerBands(close, window=20, window_dev=2)
    u = bb.bollinger_hband()
    l = bb.bollinger_lband()
    mid = bb.bollinger_mavg()
    width = ((u - l) / mid.replace(0, float("nan"))) * 100.0
    w = width.dropna()
    if len(w) < 30:
        return None
    tail = w.iloc[-lookback:] if len(w) > lookback else w
    cur = float(tail.iloc[-1])
    below = (tail < cur).sum()
    return float(below / len(tail) * 100.0)


def _normalize_watchlist(watchlist: Any) -> list[str]:
    """Ensure we have a list of tickers — a bare string would iterate per-character (broken)."""
    if watchlist is None:
        return []
    if isinstance(watchlist, str):
        s = watchlist.upper().strip()
        return [s] if s else []
    try:
        return [str(x).upper().strip() for x in watchlist if x is not None and str(x).strip()]
    except TypeError:
        return []


def _yf_history_scan(symbol: str, period: str = "6mo") -> pd.DataFrame:
    """Fresh Yahoo history for Stock-of-the-day (bypasses @st.cache_data to avoid any stale/wrong series)."""
    sym = symbol.upper().strip()
    if not sym:
        return pd.DataFrame()
    try:
        df = yf.Ticker(sym).history(period=period, auto_adjust=True)
        return df if isinstance(df, pd.DataFrame) and not df.empty else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


_spy_blend_cache: tuple[float, pd.DataFrame | None] | None = None


def _cached_spy_for_ts_blend() -> pd.DataFrame | None:
    """Reuse SPY history for the Research MTF blend so we do not refetch Yahoo on every bar."""
    global _spy_blend_cache
    now = time.time()
    if _spy_blend_cache is not None and now - _spy_blend_cache[0] < 120.0:
        return _spy_blend_cache[1]
    h = _yf_history_scan("SPY", "6mo")
    out = h if not h.empty else None
    _spy_blend_cache = (now, out)
    return out


def _build_scan_universe(mode: str, watchlist: list[str]) -> list[str]:
    wl = _normalize_watchlist(watchlist)
    pool = list(SCAN_UNIVERSE_POOL)
    if mode == "watchlist_only":
        out = sorted(set(wl))
    elif mode == "pool_only":
        out = sorted(set(pool))
    else:
        out = sorted(set(wl) | set(pool))
    return out


def _sod_spy_excess_20bar(sym_hist: pd.DataFrame, spy_hist: pd.DataFrame | None) -> tuple[float, str]:
    """Extra return vs SPY over last ~20 overlapping sessions (no extra Yahoo calls if spy passed in)."""
    if spy_hist is None or spy_hist.empty or sym_hist.empty:
        return 0.0, ""
    try:
        common = sym_hist.index.intersection(spy_hist.index)
        if len(common) < 22:
            return 0.0, ""
        s = sym_hist.loc[common, "Close"].iloc[-21:]
        p = spy_hist.loc[common, "Close"].iloc[-21:]
        rs = (float(s.iloc[-1] / s.iloc[0] - 1) - float(p.iloc[-1] / p.iloc[0] - 1)) * 100.0
        bonus = max(-6.0, min(6.0, rs * 0.45))
        return bonus, f"vs SPY (~20 sessions): {rs:+.1f}%"
    except Exception:
        return 0.0, ""


def _sod_risk_liquidity_extras(close: pd.Series, vol: pd.Series) -> tuple[float, str, str]:
    """Risk-adjusted drift (mean/std of daily returns) + notional volume vs 20d median."""
    extra_score = 0.0
    r1 = ""
    r2 = ""
    if len(close) >= 25 and len(vol) >= 25:
        chg = close.pct_change().dropna()
        tail = chg.iloc[-20:]
        if len(tail) >= 15 and float(tail.std()) > 1e-12:
            m = float(tail.mean() * 100.0)
            s = float(tail.std() * 100.0)
            sharpe_like = m / max(s, 1e-6)
            rk = max(-5.0, min(5.0, sharpe_like * 2.2))
            extra_score += rk * 0.35
            r1 = f"20d risk-adj drift: {sharpe_like:.2f} (mean {m:+.2f}% / vol {s:.2f}%)"
    if len(close) >= 22:
        dv = (close * vol).iloc[-21:]
        last_dv = float((close * vol).iloc[-1])
        med = float(dv.median())
        if med > 0:
            ratio = last_dv / med
            lq = max(-4.0, min(4.0, (ratio - 1.0) * 2.5))
            extra_score += lq * 0.25
            r2 = f"Notional volume vs 20d median: {ratio:.2f}x"
    return extra_score, r1, r2


def _quick_momentum_target_score(
    hist: pd.DataFrame, target_pct: float, spy_hist: pd.DataFrame | None = None
) -> tuple[float, list[str]]:
    """Align momentum, ATR vs goal, SPY excess, risk-adjusted drift, and liquidity (heuristic)."""
    reasons: list[str] = []
    if hist.empty or len(hist) < 35:
        return 0.0, ["Insufficient price history"]
    close = hist["Close"]
    high, low, vol = hist["High"], hist["Low"], hist["Volume"]
    r5 = _pct_return(close, 5)
    r20 = _pct_return(close, 20)
    r5v = float(r5) if r5 is not None else 0.0
    r20v = float(r20) if r20 is not None else 0.0
    rsi_s = ta.momentum.RSIIndicator(close, window=14).rsi()
    rsi = float(rsi_s.iloc[-1]) if pd.notna(rsi_s.iloc[-1]) else 50.0
    atr_s = ta.volatility.AverageTrueRange(high, low, close, window=14).average_true_range()
    atr = float(atr_s.iloc[-1]) if pd.notna(atr_s.iloc[-1]) else 0.0
    last = float(close.iloc[-1])
    atr_pct = (atr / last * 100.0) if last > 0 else 0.0
    vma = vol.rolling(20).mean().iloc[-1]
    vr = float(vol.iloc[-1] / vma) if pd.notna(vma) and float(vma) > 0 else 1.0
    tgt = max(0.15, min(20.0, float(target_pct)))
    vol_match = 1.0 - min(1.0, abs(atr_pct * 1.12 - tgt) / max(tgt, 0.35))
    mom = 0.34 * r5v + 0.24 * r20v
    rsi_adj = (1.0 - min(1.0, abs(rsi - 48) / 48)) * 10.0
    if rsi > 78:
        rsi_adj -= 10.0
    if rsi < 28:
        rsi_adj += 4.0
    vol_boost = min(11.0, max(0.0, (vr - 1.0) * 5.5))
    spy_b, spy_note = _sod_spy_excess_20bar(hist, spy_hist)
    rk_liq, rk1, rk2 = _sod_risk_liquidity_extras(close, vol)
    raw = 50.0 + mom + rsi_adj + vol_boost + vol_match * 15.0 + spy_b * 0.22 + rk_liq
    score = float(max(0.0, min(100.0, raw)))
    reasons.append(
        f"Quick profile: 5d {r5v:+.1f}% · 20d {r20v:+.1f}% · RSI {rsi:.0f} · ATR% {atr_pct:.1f} · Vol×{vr:.2f}"
    )
    reasons.append(f"Volatility vs {tgt:.2f}% goal: match {vol_match * 100:.0f}%")
    if spy_note:
        reasons.append(spy_note)
    if rk1:
        reasons.append(rk1)
    if rk2:
        reasons.append(rk2)
    return score, reasons


DEFAULT_BRAIN_CONFIG: dict[str, Any] = {
    "engine_label": None,
    "threshold_buy": 64,
    "threshold_dont": 36,
    "scale_trend": 1.0,
    "scale_mr": 1.0,
    "blend_trend_coef": 0.45,
    "blend_mr_coef": 0.55,
    "blend_trendspider": 0.18,
    "blend_price_action": 0.14,
    "blend_hype_trader": 0.08,
    "hype_reality_account_usd": None,
    "hype_reality_target_usd": 1000,
    "hype_intermarket": True,
    "hype_squeeze_fetch": True,
    "blend_disciplined_trader": 0.06,
    "disciplined_account_usd": None,
    "disciplined_risk_pct_per_trade": 0.5,
    "disciplined_daily_target_usd": None,
    "professional_presentation": True,
    "price_action_internals": True,
    "price_action_catalyst": True,
    "adx_center": 18.0,
    "adx_spread": 32.0,
    "features": {
        "use_vix": True,
        "use_roc": True,
        "use_obv": True,
        "use_di": True,
        "use_spy_rs": True,
        "use_ma200": True,
        "use_macd_cross": True,
        "use_range_52w": True,
        "use_squeeze_breakout": True,
        "use_anti_chase": True,
        "use_divergence_guard": True,
        "use_rsi_velocity": True,
        "use_cci": True,
        "use_liquidity_guard": True,
    },
    "risk_max_positions": 8,
    "risk_max_daily_loss_pct": 5.0,
    "risk_max_position_pct_cash": 28.0,
    "elite_max_stack_ui": True,
    "pro_shopping_list_ui": True,
    # Walk-forward Monte Carlo (block bootstrap); tune without code changes
    "monte_carlo_sims": 2000,
    "monte_carlo_block_len": 5,
    "monte_carlo_seed": 42,
    "correlation_matrix_period": "3mo",
    "walk_forward_horizon_bars": 5,
    "walk_forward_step": 5,
    "walk_forward_max_signals": 48,
    "walk_forward_start_bar": 55,
    "intraday_fetch_1m": True,
    "elite_beta_period": "1y",
    "elite_beta_benchmark": "SPY",
}


def _deep_merge_brain(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    out = dict(a)
    for k, v in b.items():
        if k.startswith("_"):
            continue
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge_brain(out[k], v)  # type: ignore[arg-type]
        else:
            out[k] = v
    return out


@st.cache_data(ttl=82800, show_spinner=False)
def fetch_remote_brain_json(url: str, refresh_key: int = 0) -> dict[str, Any] | None:
    """~23h cache; bump refresh_key in session to force pull."""
    try:
        r = requests.get(url, timeout=15, headers=HTTP_HEADERS)
        r.raise_for_status()
        data = json.loads(r.text)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def get_brain_config() -> dict[str, Any]:
    """
    Merge: defaults → ./brain_config.json → remote URL (env BRAIN_CONFIG_URL or sidebar).
    Update remote JSON anytime — app picks it up on next cache window or after Refresh.
    """
    cfg: dict[str, Any] = json.loads(json.dumps(DEFAULT_BRAIN_CONFIG))
    if BRAIN_CONFIG_LOCAL_PATH.exists():
        try:
            local = json.loads(BRAIN_CONFIG_LOCAL_PATH.read_text(encoding="utf-8"))
            if isinstance(local, dict):
                cfg = _deep_merge_brain(cfg, local)
        except (json.JSONDecodeError, OSError):
            pass
    url = (os.environ.get("BRAIN_CONFIG_URL") or "").strip()
    if not url:
        url = str(st.session_state.get("brain_config_url") or "").strip()
    if url.startswith(("http://", "https://")):
        rk = int(st.session_state.get("_brain_refresh_key", 0))
        remote = fetch_remote_brain_json(url, rk)
        if remote:
            cfg = _deep_merge_brain(cfg, remote)
    return cfg


def ensemble_predict(
    symbol: str,
    hist_data: pd.DataFrame,
    current_price: float,
    indicators: dict[str, Any],
    *,
    include_trendspider_blend: bool | None = None,
    include_price_action_blend: bool | None = None,
    include_hype_trader_blend: bool | None = None,
    include_disciplined_blend: bool | None = None,
    news_titles: list[str] | None = None,
) -> tuple[str, int, list[str]]:
    """
    Regime-aware ensemble v4: ADX-weighted trend vs mean-reversion, plus DI/OBV/ROC/VIX,
    MA20/50/200 structure, MACD level + histogram + recent bull cross, multi-horizon returns
    (including pullback-in-uptrend), SPY RS, 52-week range position, RSI velocity, CCI,
    Bollinger squeeze + volume expansion, anti-chase / divergence guards, and chop damping.
    Optional `blend_trendspider` mixes in the MTF/structure layer; `blend_price_action` mixes in
    the institutional checklist; `blend_hype_trader` mixes in gap/RVOL/catalyst-keyword/confluence
    proxies (not social feeds or guaranteed daily profits). `blend_disciplined_trader` adds the
    five-pattern + risk-math discipline layer (daily proxies; intraday patterns need your charts).
    Pass `news_titles` when available. Heuristic only — tune via `brain_config.json` or remote URL.
    """
    reasons: list[str] = []
    n_hist = len(hist_data)
    if n_hist < 20:
        return (
            "HOLD / WAIT",
            50,
            [
                f"Not enough bars in selected chart range ({n_hist}; need 20+). Pick a longer period (e.g. 3M)."
            ],
        )
    if n_hist < 50:
        reasons.append(
            f"Short window ({n_hist} bars): long-horizon signals (e.g. 60d returns, MA200) may be absent."
        )

    cfg = get_brain_config()
    fe: dict[str, Any] = cfg.get("features") or {}
    eng = cfg.get("engine_label") or BRAIN_ENGINE_ID

    close = hist_data["Close"]
    high = hist_data["High"]
    low = hist_data["Low"]

    adx_ind = ta.trend.ADXIndicator(high, low, close, window=14)
    adx_s = adx_ind.adx()
    adx = float(adx_s.iloc[-1]) if pd.notna(adx_s.iloc[-1]) else 20.0
    adx_c = float(cfg.get("adx_center", 18.0))
    adx_sp = max(1e-6, float(cfg.get("adx_spread", 32.0)))
    trend_weight = max(0.0, min(1.0, (adx - adx_c) / adx_sp))
    if adx >= 25:
        regime = "trending"
    elif adx <= 20:
        regime = "choppy"
    else:
        regime = "mixed"
    reasons.append(f"Regime: {regime} (ADX {adx:.0f}) · {eng}")

    trend_score = 0.0
    mr_score = 0.0

    if fe.get("use_di", True):
        try:
            pdi_s = adx_ind.adx_pos()
            ndi_s = adx_ind.adx_neg()
            pv = float(pdi_s.iloc[-1])
            nv = float(ndi_s.iloc[-1])
            if pd.notna(pv) and pd.notna(nv):
                if pv > nv + 2.0:
                    trend_score += 8
                    reasons.append("+DI above −DI (bullish directional pressure)")
                elif nv > pv + 2.0:
                    trend_score -= 7
                    reasons.append("−DI above +DI (bearish directional pressure)")
        except Exception:
            pass

    if fe.get("use_obv", True):
        if indicators.get("OBV_Trend") == "Up":
            trend_score += 5
            reasons.append("OBV rising (volume confirms upside)")
        elif indicators.get("OBV_Trend") == "Down":
            trend_score -= 4
            reasons.append("OBV falling (distribution bias)")

    if fe.get("use_roc", True):
        roc_i = ta.momentum.ROCIndicator(close, window=10)
        roc_series = roc_i.roc()
        if len(roc_series) and pd.notna(roc_series.iloc[-1]):
            roc_v = float(roc_series.iloc[-1])
            if roc_v > 3.0:
                trend_score += 5
                reasons.append(f"ROC(10) +{roc_v:.1f}% (short-term thrust)")
            elif roc_v < -3.0:
                trend_score -= 5
                reasons.append(f"ROC(10) {roc_v:.1f}% (short-term drag)")

    if fe.get("use_vix", True):
        vx = fetch_vix_skew()
        if vx > 2.5:
            trend_score -= 5
            reasons.append(f"VIX +{vx:.1f}% vs prior (risk-off — score trimmed)")
        elif vx < -2.0:
            trend_score += 3
            reasons.append(f"VIX {vx:.1f}% (complacency / risk-on tilt)")

    ma20 = float(indicators.get("MA20") or 0)
    ma50 = indicators.get("MA50")
    ma50f = float(ma50) if ma50 is not None else None

    if ma50f is not None:
        if current_price > ma20:
            trend_score += 9
            reasons.append(f"Price above 20d MA (${ma20:.2f})")
        else:
            trend_score -= 4
            reasons.append("Price below 20d MA")

        if current_price > ma50f:
            trend_score += 11
            reasons.append(f"Price above 50d MA (${ma50f:.2f})")
        else:
            trend_score -= 7
            reasons.append("Price below 50d MA")

        if ma20 > ma50f:
            trend_score += 8
            reasons.append("20d MA above 50d (bullish stack)")
        else:
            trend_score -= 5
            reasons.append("20d MA below 50d")

    ma200_raw = indicators.get("MA200")
    if fe.get("use_ma200", True) and ma200_raw is not None:
        m200 = float(ma200_raw)
        if current_price > m200:
            trend_score += 10
            reasons.append(f"Above 200d MA (${m200:.2f}) — long-term trend filter")
            if ma50f is not None and ma50f > m200:
                trend_score += 6
                reasons.append("50d above 200d (stage-2 style structure)")
        else:
            trend_score -= 8
            reasons.append(f"Below 200d MA (${m200:.2f}) — structural headwind")

    macd_val = float(indicators.get("MACD", 0))
    macd_sig = float(indicators.get("MACD_Signal", 0))
    if macd_val > macd_sig:
        trend_score += 10
        reasons.append("MACD line above signal")
    else:
        trend_score -= 7
        reasons.append("MACD line below signal")

    mh = _macd_hist_slope(close)
    if mh > 0:
        trend_score += 6
        reasons.append(f"MACD histogram rising ({mh:+.4f})")
    elif mh < 0:
        trend_score -= 4
        reasons.append(f"MACD histogram falling ({mh:+.4f})")

    if fe.get("use_macd_cross", True) and _recent_bullish_macd_cross(close):
        trend_score += 7
        reasons.append("Recent MACD bull cross (timing tailwind)")

    r5 = _pct_return(close, 5)
    r20 = _pct_return(close, 20)
    r60 = _pct_return(close, 60) if len(close) > 61 else None
    if r5 is not None:
        if r5 > 2.5:
            trend_score += 5
            reasons.append(f"+{r5:.1f}% over 5 sessions")
        elif r5 < -2.5:
            trend_score -= 5
            reasons.append(f"{r5:.1f}% over 5 sessions")
    if r20 is not None:
        if r20 > 4:
            trend_score += 6
            reasons.append(f"+{r20:.1f}% over ~20 sessions")
        elif r20 < -4:
            trend_score -= 6
            reasons.append(f"{r20:.1f}% over ~20 sessions")
    if r60 is not None and r20 is not None and r5 is not None:
        if r5 > 0 and r20 > 0 and r60 > 0:
            trend_score += 7
            reasons.append("Multi-horizon momentum aligned (5/20/60d up)")
        elif r5 is not None and r5 < -1.2 and r20 is not None and r60 is not None and r20 > 4 and r60 > 6:
            trend_score += 5
            reasons.append("Pullback inside larger uptrend (5d dip vs strong 20/60d)")
        elif r5 is not None and r5 > 2 and r20 is not None and r60 is not None and r20 < -3 and r60 < -2:
            trend_score -= 6
            reasons.append("Relief bounce inside broader weakness (trend caution)")

    if fe.get("use_range_52w", True):
        yrp = _pct_in_year_range(hist_data, current_price)
        if yrp is not None:
            if yrp >= 90:
                trend_score += 4
                reasons.append(f"Price high in chart-window range ({yrp:.0f}% of range — momentum)")
            elif yrp <= 10:
                trend_score -= 3
                reasons.append(f"Price low in chart-window range ({yrp:.0f}% — reversal or value trap risk)")

    if fe.get("use_spy_rs", True):
        rs = _spy_outperformance_20d(hist_data)
        if rs is not None:
            if rs > 1.0:
                trend_score += 10
                reasons.append(f"Outperforming SPY by ~{rs:+.1f}% over 20d window")
            elif rs < -1.0:
                trend_score -= 8
                reasons.append(f"Underperforming SPY by ~{rs:.1f}% over 20d window")

    rsi = float(indicators.get("RSI", 50))
    if rsi < 30:
        mr_score += 14
        reasons.append(f"RSI {rsi:.0f} (oversold — MR bounce bias)")
    elif rsi > 70:
        mr_score -= 12
        reasons.append(f"RSI {rsi:.0f} (overbought — MR fade bias)")
    else:
        reasons.append(f"RSI {rsi:.0f} (neutral)")

    if fe.get("use_rsi_velocity", True):
        rv = _rsi_velocity(close)
        if rv is not None:
            if rv > 7 and rsi < 42:
                mr_score += 5
                reasons.append(f"RSI inflecting up from weak area (Δ{rv:+.1f})")
            elif rv < -7 and rsi > 58:
                trend_score -= 5
                reasons.append(f"RSI rolling over from strength (Δ{rv:+.1f})")

    bb_pos = float(indicators.get("BB_Position", 50))
    if bb_pos < 22:
        mr_score += 10
        reasons.append("Near lower Bollinger band")
    elif bb_pos > 78:
        mr_score -= 6
        reasons.append("Near upper Bollinger band")

    stoch = float(indicators.get("Stochastic", 50))
    if stoch < 22:
        mr_score += 7
        reasons.append(f"Stoch oversold ({stoch:.0f})")
    elif stoch > 78:
        mr_score -= 7
        reasons.append(f"Stoch overbought ({stoch:.0f})")

    if fe.get("use_cci", True) and len(hist_data) > 22:
        try:
            cci_i = ta.trend.CCIIndicator(high, low, close, window=20)
            ccv = cci_i.cci().iloc[-1]
            if pd.notna(ccv):
                ccv = float(ccv)
                if ccv < -110:
                    mr_score += 6
                    reasons.append(f"CCI {ccv:.0f} (deep oversold)")
                elif ccv > 110:
                    mr_score -= 5
                    reasons.append(f"CCI {ccv:.0f} (stretched overbought)")
        except Exception:
            pass

    if fe.get("use_anti_chase", True) and r5 is not None:
        if r5 > 7.5 and rsi > 68:
            trend_score -= 11
            reasons.append("Anti-chase: extended 5d run + hot RSI")
        elif r5 < -7.5 and rsi < 32:
            trend_score += 5
            reasons.append("Washout setup: sharp 5d drop + cold RSI")

    vol_ratio = float(indicators.get("Vol_Ratio", 1))
    if vol_ratio > 1.5 and len(hist_data) > 1:
        recent_change = (hist_data["Close"].iloc[-1] - hist_data["Close"].iloc[-2]) / hist_data["Close"].iloc[-2]
        if recent_change > 0:
            trend_score += 8
            reasons.append(f"Volume expansion on up move ({vol_ratio:.1f}x avg)")
        else:
            trend_score -= 7
            reasons.append(f"Volume expansion on down move ({vol_ratio:.1f}x avg)")

    if fe.get("use_squeeze_breakout", True) and len(close) > 30:
        bwp = _bb_width_percentile(close)
        if bwp is not None and bwp < 20 and vol_ratio > 1.3 and len(close) > 2:
            rc = float((close.iloc[-1] - close.iloc[-2]) / close.iloc[-2] * 100.0)
            if rc > 0.35:
                trend_score += 8
                reasons.append("Volatility squeeze + expansion up (breakout bias)")
            elif rc < -0.35:
                trend_score -= 5
                reasons.append("Squeeze broke down — avoid chasing longs")

    if fe.get("use_divergence_guard", True):
        overbought_stretch = rsi > 72 and bb_pos > 80 and stoch > 74
        if overbought_stretch and trend_score > 15:
            trend_score *= 0.87
            reasons.append("Guard: overbought cluster — trimmed bullish tilt")
        washed = rsi < 28 and bb_pos < 22 and stoch < 26
        if washed and mr_score > 18:
            mr_score *= 0.88
            reasons.append("Guard: oversold cluster — MR score tempered (capitulation noise)")

    bwp_chop = _bb_width_percentile(close)
    if adx < 17 and bwp_chop is not None and bwp_chop < 25:
        chop_k = 0.88 if adx < 14 else 0.92
        trend_score *= chop_k
        mr_score *= chop_k
        reasons.append(
            "Chop regime: low ADX + tight bands — lower conviction"
            + (" (ultra-chop: ADX<14)" if adx < 14 else "")
        )

    if fe.get("use_liquidity_guard", True) and vol_ratio < 0.58:
        trend_score *= 0.86
        mr_score *= 0.94
        reasons.append("Liquidity guard: volume well below 20d avg — scores damped")

    atr = float(indicators.get("ATR", 0) or 0)
    if current_price > 0 and atr > 0:
        atr_pct = atr / current_price * 100
        if atr_pct > 4.5:
            reasons.append(f"High ATR% ({atr_pct:.1f}%) — wide swings; score damped")
            trend_score *= 0.85
            mr_score *= 0.85

    trend_score *= float(cfg.get("scale_trend", 1.0))
    mr_score *= float(cfg.get("scale_mr", 1.0))

    btc = float(cfg.get("blend_trend_coef", 0.45))
    bmc = float(cfg.get("blend_mr_coef", 0.55))
    combined = trend_weight * trend_score + (1.0 - trend_weight) * (btc * trend_score + bmc * mr_score)
    score = 50.0 + combined

    ts_w = float(cfg.get("blend_trendspider", 0.18))
    if include_trendspider_blend is False:
        ts_w = 0.0
    if ts_w > 0:
        try:
            hist_w = fetch_weekly_history(symbol)
            spy_hist = _cached_spy_for_ts_blend()
            tgt = float(cfg.get("sod_target_pct", 1.5))
            ts_score, ts_reasons, _ts_comp = trend_spider_layer_score(
                hist_data, hist_w, spy_hist, target_pct=tgt
            )
            score = (1.0 - ts_w) * score + ts_w * ts_score
            reasons.append(
                f"MTF/structure layer blend ({100 * ts_w:.0f}% weight; layer {ts_score:.0f}/100)"
            )
            for tr in ts_reasons[:6]:
                reasons.append(tr)
        except Exception:
            reasons.append("MTF/structure blend skipped (data)")

    pa_w = float(cfg.get("blend_price_action", 0.0))
    if include_price_action_blend is False:
        pa_w = 0.0
    if pa_w > 0:
        try:
            p_int = cfg.get("price_action_internals", True)
            p_cat = cfg.get("price_action_catalyst", True)
            pa_score, pa_reasons, _pa_comp = institutional_checklist_score(
                hist_data,
                symbol,
                include_internals=bool(p_int),
                include_catalyst_fetch=bool(p_cat),
            )
            score = (1.0 - pa_w) * score + pa_w * pa_score
            reasons.append(
                f"Price-action checklist blend ({100 * pa_w:.0f}% weight; layer {pa_score:.0f}/100)"
            )
            for pr in pa_reasons[:14]:
                reasons.append(pr)
        except Exception:
            reasons.append("Price-action checklist blend skipped (data)")

    hype_w = float(cfg.get("blend_hype_trader", 0.0))
    if include_hype_trader_blend is False:
        hype_w = 0.0
    if hype_w > 0:
        try:
            ra = cfg.get("hype_reality_account_usd")
            rt = cfg.get("hype_reality_target_usd")
            ra_f = float(ra) if ra is not None and str(ra).strip() != "" else None
            rt_f = float(rt) if rt is not None and str(rt).strip() != "" else None
            h_score, h_reasons, _h_meta = hype_daytrading_layer_score(
                symbol,
                hist_data,
                indicators,
                news_titles,
                reality_account_usd=ra_f,
                reality_target_usd=rt_f,
                include_intermarket=bool(cfg.get("hype_intermarket", True)),
                include_squeeze_fetch=bool(cfg.get("hype_squeeze_fetch", True)),
            )
            score = (1.0 - hype_w) * score + hype_w * h_score
            reasons.append(
                f"Hype/confluence layer blend ({100 * hype_w:.0f}% weight; layer {h_score:.0f}/100)"
            )
            for hr in h_reasons[:18]:
                reasons.append(hr)
        except Exception:
            reasons.append("Hype/confluence layer blend skipped (data)")

    disc_w = float(cfg.get("blend_disciplined_trader", 0.0))
    if include_disciplined_blend is False:
        disc_w = 0.0
    if disc_w > 0:
        try:
            d_acct = cfg.get("disciplined_account_usd")
            if d_acct is None or str(d_acct).strip() == "":
                d_acct = cfg.get("hype_reality_account_usd")
            d_tgt = cfg.get("disciplined_daily_target_usd")
            if d_tgt is None or str(d_tgt).strip() == "":
                d_tgt = cfg.get("hype_reality_target_usd")
            d_acct_f = float(d_acct) if d_acct is not None and str(d_acct).strip() != "" else None
            d_tgt_f = float(d_tgt) if d_tgt is not None and str(d_tgt).strip() != "" else None
            rp = float(cfg.get("disciplined_risk_pct_per_trade", 0.5))
            d_score, d_reasons, _d_meta = disciplined_trader_layer_score(
                symbol,
                hist_data,
                indicators,
                news_titles,
                account_usd=d_acct_f,
                risk_pct_per_trade=rp,
                daily_target_usd=d_tgt_f,
            )
            score = (1.0 - disc_w) * score + disc_w * d_score
            reasons.append(
                f"Discipline / 5-pattern layer blend ({100 * disc_w:.0f}% weight; layer {d_score:.0f}/100)"
            )
            for dr in d_reasons[:16]:
                reasons.append(dr)
        except Exception:
            reasons.append("Discipline layer blend skipped (data)")

    confidence = int(max(0, min(100, round(score))))

    t_buy = int(cfg.get("threshold_buy", 64))
    t_dont = int(cfg.get("threshold_dont", 36))
    if confidence >= t_buy:
        verdict = "BUY"
    elif confidence <= t_dont:
        verdict = "DON'T BUY"
    else:
        verdict = "HOLD / WAIT"

    reasons.append(
        f"Blend: {100 * trend_weight:.0f}% trend / {100 * (1 - trend_weight):.0f}% MR mix "
        f"(coefs {btc:.2f}/{bmc:.2f}) · thresholds BUY≥{t_buy} / DON'T≤{t_dont}"
    )

    return verdict, confidence, reasons


def run_ensemble_walkforward_backtest(
    symbol: str,
    hist_data: pd.DataFrame,
    *,
    horizon_bars: int = 5,
    step: int = 5,
    max_signals: int = 32,
) -> dict[str, Any] | None:
    """
    Sampled walk-forward: when the ensemble would have said BUY (≥ threshold), measure
    forward close-to-close return over `horizon_bars`. Heuristic only — not NinjaTrader-grade backtest.
    """
    if hist_data.empty or len(hist_data) < 60:
        return None
    cfg = get_brain_config()
    t_buy = int(cfg.get("threshold_buy", 64))
    horizon_bars = int(cfg.get("walk_forward_horizon_bars", horizon_bars))
    step = max(1, int(cfg.get("walk_forward_step", step)))
    max_signals = int(cfg.get("walk_forward_max_signals", max_signals))
    start = int(cfg.get("walk_forward_start_bar", 55))
    _hi = len(hist_data) - horizon_bars - 1
    start = max(20, min(start, max(20, _hi)))
    close = hist_data["Close"]
    rets: list[float] = []
    for i in range(start, len(hist_data) - horizon_bars, step):
        if len(rets) >= max_signals:
            break
        sl = hist_data.iloc[: i + 1]
        price = float(sl["Close"].iloc[-1])
        ind = get_10_key_indicators(sl, price)
        if not ind:
            continue
        verdict, conf, _ = ensemble_predict(
            symbol,
            sl,
            price,
            ind,
            include_trendspider_blend=False,
            include_price_action_blend=False,
            include_hype_trader_blend=False,
            include_disciplined_blend=False,
        )
        if verdict == "BUY" and conf >= t_buy:
            fwd = float(close.iloc[i + horizon_bars] / close.iloc[i] - 1.0) * 100.0
            rets.append(fwd)
    if not rets:
        return {"n_signals": 0, "message": "No BUY signals in sampled windows."}
    wins = sum(1 for r in rets if r > 0)
    out: dict[str, Any] = {
        "n_signals": len(rets),
        "win_rate_pct": 100.0 * wins / len(rets),
        "avg_fwd_return_pct": sum(rets) / len(rets),
        "horizon_bars": horizon_bars,
        "step": step,
    }
    out.update(enrich_trade_returns(rets))
    out["trade_returns_pct"] = rets
    return out


def run_stock_of_day_scan(target_pct: float, universe_mode: str, watchlist: Any) -> dict[str, Any] | None:
    """
    Rank symbols: quick momentum + ensemble brain + TrendSpider-style layer (MTF, structure,
    RSI/MACD confluence, tape). Does not predict guaranteed returns — ranks setups vs your goal.
    """
    wl = _normalize_watchlist(watchlist)
    symbols = _build_scan_universe(universe_mode, wl)
    if not symbols:
        return None
    ranked: list[tuple[str, float, float, float, list[str]]] = []
    # Need 50+ bars for ensemble_predict; 6mo daily is safer than 3mo for thin names.
    min_bars = 55
    spy_hist = _yf_history_scan("SPY", "6mo")
    for sym in symbols:
        try:
            hist = _yf_history_scan(sym, "6mo")
            if hist.empty or len(hist) < min_bars:
                continue
            hist_w = fetch_weekly_history(sym)
            q_score, q_reasons = _quick_momentum_target_score(hist, target_pct, spy_hist=spy_hist)
            ts_score, ts_reasons, _ts_comp = trend_spider_layer_score(
                hist, hist_w, spy_hist, target_pct=float(target_pct)
            )
            price = float(hist["Close"].iloc[-1])
            ind = get_10_key_indicators(hist, price)
            if not ind:
                continue
            verdict, conf, ens_reasons = ensemble_predict(
                sym,
                hist,
                price,
                ind,
                include_trendspider_blend=False,
                include_price_action_blend=False,
                include_hype_trader_blend=False,
                include_disciplined_blend=False,
            )
            ens_center = (conf - 50.0) * 0.52
            blend = 50.0 + ens_center
            # Heavier weight on automated MTF/structure layer + ensemble; quick score anchors momentum fit.
            final = 0.17 * q_score + 0.43 * blend + 0.40 * ts_score
            if verdict == "DON'T BUY":
                final *= 0.84
            elif verdict == "BUY":
                final *= 1.06
            final = max(0.0, min(100.0, final))
            reasons = (
                q_reasons
                + [f"Brain: {verdict} (score {conf})"]
                + [f"TS-style layer: {ts_score:.1f}/100"]
                + ts_reasons[:7]
                + ens_reasons[:4]
            )
            ranked.append((sym, final, q_score, ts_score, reasons))
        except Exception:
            continue
    if not ranked:
        return None
    # Tie-break: score, then TS layer, then quick momentum, then ticker (deterministic).
    ranked.sort(key=lambda x: (-x[1], -x[3], -x[2], x[0]))
    best = ranked[0]
    return {
        "symbol": best[0],
        "pick_score": best[1],
        "quick_score": best[2],
        "ts_layer_score": best[3],
        "reasons": best[4],
        "runner_up": [(r[0], round(r[1], 1)) for r in ranked[1:6]],
        "scanned": len(symbols),
        "ranked_count": len(ranked),
    }


def ai_generate_buy_reason(symbol: str, hist_data: pd.DataFrame, indicators: dict[str, Any]) -> str:
    reasons: list[str] = []

    rsi = float(indicators.get("RSI", 50))
    if rsi < 40:
        reasons.append(f"RSI {rsi:.0f} (pullback)")
    elif rsi > 60:
        reasons.append(f"momentum RSI {rsi:.0f}")

    ma20 = float(indicators.get("MA20") or 0)
    if ma20 and float(hist_data["Close"].iloc[-1]) > ma20:
        reasons.append("above 20-day MA")

    macd_val = float(indicators.get("MACD", 0))
    macd_sig = float(indicators.get("MACD_Signal", 0))
    if macd_val > macd_sig:
        reasons.append("MACD bullish crossover")

    vol_ratio = float(indicators.get("Vol_Ratio", 1))
    if vol_ratio > 1.3:
        reasons.append(f"high volume ({vol_ratio:.1f}x)")

    if not reasons:
        reasons.append("favorable technical setup")

    return f"AI bought {symbol} because: " + ", ".join(reasons[:3]) + "."


def _atr_pct(indicators: dict[str, Any], price: float) -> float:
    atr = float(indicators.get("ATR") or 0)
    if price <= 0:
        return 1.5
    return max(0.25, (atr / price) * 100)


def risk_budget_dollars(
    buying_power: float,
    confidence: int,
    atr_pct: float,
    max_pct: float,
    vix_pct_change: float,
) -> float:
    """Volatility- and confidence-scaled notional; shrinks when VIX spikes."""
    conf = max(45, min(100, confidence))
    conf_k = (conf / 100.0) ** 1.35
    vol_k = min(1.2, max(0.38, 2.9 / max(atr_pct, 0.5)))
    if vix_pct_change > 5.0:
        vix_k = 0.52
    elif vix_pct_change > 2.5:
        vix_k = 0.68
    elif vix_pct_change < -2.0:
        vix_k = 1.05
    else:
        vix_k = 1.0
    cap = max(0.02, min(max_pct, 0.22))
    raw = buying_power * cap * conf_k * vol_k * vix_k
    return max(0.0, min(raw, buying_power * cap * 1.05))


def _live_day_rollover() -> None:
    d = date.today().isoformat()
    if st.session_state.get("_live_day") != d:
        st.session_state["_live_day"] = d
        st.session_state["_live_orders_today"] = 0


def live_eligible_for_buy(symbol: str) -> tuple[bool, str]:
    _live_day_rollover()
    cap = int(st.session_state.get("live_max_orders_per_day", 6))
    if int(st.session_state.get("_live_orders_today", 0)) >= cap:
        return False, f"Daily auto-live cap ({cap}) reached."
    sym = symbol.upper()
    cd = st.session_state.get("_live_cooldown") or {}
    last = float(cd.get(sym, 0.0))
    wait = int(st.session_state.get("live_cooldown_minutes", 45)) * 60
    elapsed = time.time() - last
    if last > 0 and elapsed < wait:
        return False, f"Cooldown ~{int((wait - elapsed) // 60) + 1}m left for {sym}."
    return True, ""


def record_live_buy(symbol: str) -> None:
    _live_day_rollover()
    st.session_state["_live_orders_today"] = int(st.session_state.get("_live_orders_today", 0)) + 1
    cd = st.session_state.setdefault("_live_cooldown", {})
    cd[symbol.upper()] = time.time()


def portfolio_total_value() -> float:
    total = float(st.session_state.paper_balance)
    for sym, data in st.session_state.paper_holdings.items():
        p = get_latest_price(sym)
        if p is not None:
            total += data["shares"] * p
    return total


def refresh_daily_anchor() -> None:
    today = date.today().isoformat()
    anchor_d = st.session_state.get("_equity_anchor_date")
    total = portfolio_total_value()
    if anchor_d != today:
        st.session_state["_equity_anchor_date"] = today
        st.session_state["_equity_anchor_value"] = total
        save_paper_state_to_disk()
    anchor_v = st.session_state.get("_equity_anchor_value")
    if anchor_v is None:
        st.session_state["_equity_anchor_value"] = total
        anchor_v = total
        save_paper_state_to_disk()
    st.session_state.daily_pnl = total - float(anchor_v)


def update_paper_account_pnl() -> None:
    refresh_daily_anchor()
    total_value = portfolio_total_value()
    st.session_state.all_time_pnl = total_value - STARTING_BALANCE
    append_equity_point(total_value)

    today = datetime.now().date()
    if today != st.session_state.last_update:
        if today.weekday() == 0:
            st.session_state.weekly_pnl = 0
        if today.day == 1:
            st.session_state.monthly_pnl = 0
        if today.month == 1 and today.day == 1:
            st.session_state.yearly_pnl = 0
        st.session_state.last_update = today


def ai_paper_trading_decision(
    symbol: str,
    hist_data: pd.DataFrame,
    current_price: float,
    indicators: dict[str, Any],
    verdict: str,
    confidence: int,
) -> str | None:
    if not st.session_state.get("auto_paper_trades", True):
        return None
    if not is_market_open():
        return None
    refresh_daily_anchor()
    cfg_bt = get_brain_config()
    limits = limits_from_brain(cfg_bt)
    limits = replace(
        limits,
        max_positions=int(st.session_state.get("max_paper_positions", limits.max_positions)),
    )

    if symbol in st.session_state.paper_holdings:
        if confidence < 34 or verdict == "DON'T BUY":
            shares = st.session_state.paper_holdings[symbol]["shares"]
            value = shares * current_price
            st.session_state.paper_balance += value
            del st.session_state.paper_holdings[symbol]
            save_paper_state_to_disk()
            return f"Sold {shares} shares of {symbol} (signal weakened — conf {confidence}%)"
    else:
        if len(st.session_state.paper_holdings) >= limits.max_positions:
            return None
        t_buy = int(cfg_bt.get("threshold_buy", 64))
        if confidence >= t_buy and verdict == "BUY":
            anchor_v = float(st.session_state.get("_equity_anchor_value") or portfolio_total_value())
            daily_pnl = float(st.session_state.get("daily_pnl", 0))
            cash = float(st.session_state.paper_balance)
            ok_risk, risk_msg = paper_buy_allowed(
                cash=cash,
                equity_start_today=anchor_v,
                daily_pnl=daily_pnl,
                n_positions=len(st.session_state.paper_holdings),
                confidence=confidence,
                verdict=verdict,
                limits=limits,
            )
            if not ok_risk:
                return risk_msg
            atrp = _atr_pct(indicators, current_price)
            vx = fetch_vix_skew()
            base_cap = min(0.25, max(0.03, float(st.session_state.target_daily_gain) / 100.0 * 3.5))
            budget = risk_budget_dollars(cash, confidence, atrp, base_cap, vx)
            pct_cap = max(0.02, min(0.5, limits.max_position_pct_of_cash / 100.0))
            position_size = min(budget, cash * pct_cap)
            shares_to_buy = int(position_size / current_price)

            if shares_to_buy > 0 and st.session_state.paper_balance >= shares_to_buy * current_price:
                cost = shares_to_buy * current_price
                st.session_state.paper_balance -= cost
                reason = ai_generate_buy_reason(symbol, hist_data, indicators)
                st.session_state.paper_holdings[symbol] = {
                    "shares": shares_to_buy,
                    "buy_price": current_price,
                    "buy_date": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    "reason": reason,
                }
                save_paper_state_to_disk()
                return f"Bought {shares_to_buy} shares of {symbol} at ${current_price:.2f} (vol-aware size)"
    return None


def ai_live_trading_decision(
    symbol: str,
    current_price: float,
    verdict: str,
    confidence: int,
    indicators: dict[str, Any],
) -> str | None:
    if not st.session_state.live_trading_active:
        return None

    if not st.session_state.broker_connected or st.session_state.broker_api is None:
        return "Live trading is on, but broker is not connected."

    if not is_market_open():
        return "Market is closed. No live order sent."

    min_c = int(st.session_state.get("live_min_confidence", 74))
    if verdict != "BUY" or confidence < min_c:
        return None

    ok, err = live_eligible_for_buy(symbol)
    if not ok:
        return err

    bp = float(st.session_state.get("broker_buying_power") or 0)
    if bp <= 0:
        bp = float(st.session_state.get("broker_cash") or 0)
    if bp <= 0:
        return "No buying power / cash from broker."

    atrp = _atr_pct(indicators, current_price)
    vx = fetch_vix_skew()
    max_pct = float(st.session_state.get("live_max_position_pct_bp", 0.12))
    dollars = risk_budget_dollars(bp, confidence, atrp, max_pct, vx)
    qty = max(1, int(dollars / current_price))

    max_shares_bp = int((bp * max_pct * 1.15) / current_price)
    qty = min(qty, max_shares_bp)

    ok_order, msg = send_order(symbol, qty, "buy")
    if ok_order:
        record_live_buy(symbol)
        return f"{msg} | Sizing: vol-aware ~${dollars:,.0f} notional (VIX Δ {vx:+.1f}%, ATR% {atrp:.1f})."
    return msg


def vital_digest_html(fund: dict[str, Any]) -> str:
    """Second-row vital stats (Sector, P/E, div, earnings, etc.)."""
    order = [
        "Sector",
        "Industry",
        "Beta",
        "P/E (trail/fwd)",
        "Div yield",
        "52W high",
        "52W low",
        "Next earnings",
        "Short % float",
        "EV/EBITDA",
    ]
    parts: list[str] = []
    for k in order:
        v = fund.get(k)
        if v is not None and str(v).strip():
            parts.append(
                f'<span class="tv-vital-chip"><span class="tv-lbl">{html.escape(k)}</span> '
                f'<span class="tv-num">{html.escape(str(v))}</span></span>'
            )
    if not parts:
        return ""
    return (
        '<div class="tv-vital-strip">'
        + "".join(parts)
        + "</div>"
    )


def news_breaking_banner_html(title: str, link: str, source: str) -> str:
    safe_title = html.escape(title)
    safe_source = html.escape(source)
    safe_link = html.escape(link, quote=True)
    return f"""
    <div class="news-breaking-banner">
      <span class="news-breaking-label">Breaking / material</span>
      <strong>{safe_title}</strong>
      <span class="news-breaking-src">{safe_source}</span>
      <a href="{safe_link}" target="_blank" rel="noopener noreferrer">Open →</a>
    </div>
    """


def news_card_html(title: str, link: str, source: str, *, breaking: bool = False) -> str:
    safe_title = html.escape(title)
    safe_source = html.escape(source)
    safe_link = html.escape(link, quote=True)
    extra = " news-card-hot" if breaking else ""
    return f"""
    <div class="news-card{extra}">
        <strong>{safe_title}</strong><br>
        <small>Source: {safe_source}</small><br>
        <a href="{safe_link}" target="_blank" rel="noopener noreferrer">Read more →</a>
    </div>
    """


def holding_card_html(sym: str, data: dict[str, Any], current_p: float | None) -> str:
    safe_sym = html.escape(sym)
    buy_price = float(data["buy_price"])
    shares = int(data["shares"])
    buy_date = html.escape(str(data.get("buy_date", "")))
    reason = html.escape(str(data.get("reason", "")))

    if current_p is not None:
        pnl = (current_p - buy_price) * shares
        pnl_pct = ((current_p / buy_price) - 1) * 100 if buy_price else 0
        color = "#38A169" if pnl >= 0 else "#E53E3E"
        return f"""
        <div class="holding-card">
            <div style="display:flex; justify-content:space-between;">
                <span><strong>{safe_sym}</strong> — {shares} shares @ ${buy_price:.2f}</span>
                <span style="color:{color};">${pnl:+.2f} ({pnl_pct:+.1f}%)</span>
            </div>
            <div style="margin-top:8px; color:#4A5568; font-size:0.9rem;">Bought: {buy_date}</div>
            <div style="margin-top:6px; color:#4A5568; font-size:0.85rem;">{reason}</div>
        </div>
        """
    return f"""
    <div class="holding-card"><strong>{safe_sym}</strong> — {shares} shares @ ${buy_price:.2f}</div>
    """


def tradingview_quote_strip_html(
    symbol: str,
    company: str,
    chart_data: pd.DataFrame,
    hist_data: pd.DataFrame,
    *,
    market_cap: str,
    session_label: str,
    timeframe_label: str,
    period_return_pct: float | None,
) -> str:
    """Quote row: period return (whole chart window), last bar vs prior bar, OHLC/Vol, cap."""
    safe_sym = html.escape(symbol)
    safe_co = html.escape(company or symbol)
    safe_tf = html.escape(str(timeframe_label))
    df = chart_data if not chart_data.empty else hist_data
    if df.empty:
        return f'<div class="tv-quote-strip"><span class="tv-sym">{safe_sym}</span> — no bar data</div>'

    last = df.iloc[-1]
    prev_row = df.iloc[-2] if len(df) > 1 else None
    try:
        c = float(last["Close"])
        o = float(last["Open"]) if "Open" in last else c
        h = float(last["High"]) if "High" in last else c
        low_v = float(last["Low"]) if "Low" in last else c
        vol = float(last["Volume"]) if "Volume" in last and pd.notna(last["Volume"]) else None
    except (TypeError, ValueError, KeyError):
        return f'<div class="tv-quote-strip"><span class="tv-sym">{safe_sym}</span> — bad bar data</div>'

    prev_c = float(prev_row["Close"]) if prev_row is not None else c
    chg = c - prev_c
    chg_pct = (chg / prev_c) * 100 if prev_c else 0.0
    up = chg >= 0
    col = TV_GREEN if up else TV_RED
    chg_s = f"{chg:+.2f}" if abs(chg) < 1000 else f"{chg:+.1f}"
    pct_s = f"{chg_pct:+.2f}%"

    pr = period_return_pct
    pr_col = TV_MUTED
    pr_s = "—"
    if pr is not None and isinstance(pr, (int, float)) and pd.notna(pr) and math.isfinite(float(pr)):
        pr_s = f"{pr:+.2f}%"
        pr_col = TV_GREEN if pr >= 0 else TV_RED

    def fmt_price(x: float) -> str:
        return f"{x:,.2f}" if x < 10_000 else f"{x:,.0f}"

    vol_s = "—"
    if vol is not None and vol >= 1e9:
        vol_s = f"{vol / 1e9:.2f}B"
    elif vol is not None and vol >= 1e6:
        vol_s = f"{vol / 1e6:.2f}M"
    elif vol is not None and vol >= 1e3:
        vol_s = f"{vol / 1e3:.2f}K"
    elif vol is not None:
        vol_s = f"{vol:.0f}"

    mc = html.escape(str(market_cap))
    sess = html.escape(session_label)

    html_out = f"""
<div class="tv-quote-strip">
  <div class="tv-q-head">
    <span class="tv-sym">{safe_sym}</span>
    <span class="tv-name">{safe_co}</span>
    <span class="tv-exchange">US · delayed</span>
  </div>
  <div class="tv-q-main">
    <div class="tv-period-line" style="font-size:1.35rem;font-weight:700;color:{pr_col};margin-bottom:6px;">
      {safe_tf} window: <span class="tv-num">{pr_s}</span>
    </div>
    <div class="tv-last-block">
      <span class="tv-last">{fmt_price(c)}</span>
      <span class="tv-chg" style="color:{col};">Last bar vs prior: {chg_s} ({pct_s})</span>
    </div>
    <div class="tv-ohlc-grid">
      <div class="tv-cell"><span class="tv-lbl">O</span><span class="tv-num">{fmt_price(o)}</span></div>
      <div class="tv-cell"><span class="tv-lbl">H</span><span class="tv-num">{fmt_price(h)}</span></div>
      <div class="tv-cell"><span class="tv-lbl">L</span><span class="tv-num">{fmt_price(low_v)}</span></div>
      <div class="tv-cell"><span class="tv-lbl">C</span><span class="tv-num">{fmt_price(c)}</span></div>
      <div class="tv-cell tv-vol"><span class="tv-lbl">Vol</span><span class="tv-num">{html.escape(vol_s)}</span></div>
    </div>
    <div class="tv-q-meta">
      <span class="tv-meta-pill">{sess}</span>
      <span class="tv-meta-pill">Mkt cap <span class="tv-num">{mc}</span></span>
    </div>
  </div>
</div>
"""
    return html_out.replace("$", "&#36;")


def figure_price_chart(
    chart_data: pd.DataFrame, symbol: str, style: str, show_ma: bool, *, dark: bool = False
) -> go.Figure:
    if chart_data.empty:
        return go.Figure()

    # Charts use TradingView-style colors whenever dark=True (default in Research).
    bg = TV_BG if dark else "white"
    paper = TV_PANEL if dark else "#F4F7FC"
    grid = TV_GRID if dark else "#E2E8F0"
    ma_col = "#ff9800" if dark else "#D69E2E"
    line_col = TV_ACCENT if dark else "#3182CE"
    inc = TV_GREEN
    dec = TV_RED
    font_col = TV_TEXT if dark else "#1A202C"

    if style == "candles" and all(c in chart_data.columns for c in ("Open", "High", "Low", "Close")):
        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.03,
            row_heights=[0.72, 0.28],
        )
        fig.add_trace(
            go.Candlestick(
                x=chart_data.index,
                open=chart_data["Open"],
                high=chart_data["High"],
                low=chart_data["Low"],
                close=chart_data["Close"],
                name=symbol,
                increasing_line_color=inc,
                increasing_fillcolor=inc,
                decreasing_line_color=dec,
                decreasing_fillcolor=dec,
            ),
            row=1,
            col=1,
        )
        colors = [
            dec if chart_data["Close"].iloc[i] < chart_data["Open"].iloc[i] else inc
            for i in range(len(chart_data))
        ]
        fig.add_trace(
            go.Bar(x=chart_data.index, y=chart_data["Volume"], name="Volume", marker_color=colors, opacity=0.75),
            row=2,
            col=1,
        )
        if show_ma and len(chart_data) >= 20:
            ma20 = chart_data["Close"].rolling(20).mean()
            fig.add_trace(
                go.Scatter(x=chart_data.index, y=ma20, name="MA20", line=dict(color=ma_col, width=1.5)),
                row=1,
                col=1,
            )
        fig.update_layout(
            height=420,
            margin=dict(l=0, r=0, t=24, b=0),
            plot_bgcolor=bg,
            paper_bgcolor=paper,
            font=dict(color=font_col, size=12),
            xaxis_rangeslider_visible=False,
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            dragmode=False,
            uirevision="tv-chart",
        )
        fig.update_yaxes(title_text="Price", row=1, col=1, gridcolor=grid, zerolinecolor=grid)
        fig.update_yaxes(title_text="Vol", row=2, col=1, gridcolor=grid, zerolinecolor=grid)
        fig.update_xaxes(gridcolor=grid, zerolinecolor=grid)
        return fig

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=chart_data.index,
            y=chart_data["Close"],
            mode="lines",
            name="Close",
            line=dict(color=line_col, width=2.5),
        )
    )
    if show_ma and len(chart_data) >= 20:
        ma20 = chart_data["Close"].rolling(20).mean()
        fig.add_trace(go.Scatter(x=chart_data.index, y=ma20, name="MA20", line=dict(color=ma_col, width=1.5)))
    fig.update_layout(
        height=360,
        margin=dict(l=0, r=0, t=10, b=10),
        plot_bgcolor=bg,
        paper_bgcolor=paper,
        font=dict(color=font_col),
        xaxis=dict(showgrid=True, gridcolor=grid),
        yaxis=dict(showgrid=True, gridcolor=grid),
        dragmode=False,
        uirevision="tv-chart",
    )
    return fig


def render_sidebar() -> None:
    with st.sidebar:
        if is_auth_required() and current_user():
            st.caption(f"Signed in as **{html.escape(current_user() or '')}**")
            if st.button("Log out", key="auth_logout_btn"):
                logout()
                st.rerun()
            with st.expander("Change password", expanded=False):
                st.caption(f"{password_policy_summary()} Enter **current** password, **new** password, and a fresh **6-digit** code.")
                cp_old = st.text_input("Current password", type="password", key="cp_old_pw")
                cp_new = st.text_input("New password", type="password", key="cp_new_pw")
                cp_new2 = st.text_input("New password again", type="password", key="cp_new2_pw")
                cp_totp = st.text_input("Authenticator code", max_chars=8, key="cp_totp")
                if st.button("Save new password", key="cp_save_btn"):
                    if (cp_new or "") != (cp_new2 or ""):
                        st.error("New passwords do not match.")
                    else:
                        ok, msg = update_password_for_user(
                            current_user() or "",
                            cp_old or "",
                            cp_new or "",
                            cp_totp or "",
                        )
                        if ok:
                            st.success(msg)
                        else:
                            st.error(msg)
            st.markdown("---")
        elif is_auth_required() and not is_auth_disabled_by_env():
            st.caption("🔒 Authentication enabled")
        with st.expander("Security & always-on trading", expanded=False):
            st.markdown(
                """
**Network**
- `.streamlit/config.toml` uses **`127.0.0.1`** — only **this Mac** can open the browser.  
  To use an **iPad on the same Wi‑Fi**, you’d change that to `0.0.0.0` (weaker privacy).
- Turn on the **macOS firewall**: *System Settings → Network → Firewall*.
- **No web app** can make you invisible online or replace a real firewall. Don’t **port-forward** Streamlit to the public internet.

**Login / session**
- Set **`AUTH_SECRET_KEY`** (long random string) in your environment so you **stay signed in** across refreshes via a **signed** cookie (`AUTH_SESSION_DAYS`, default 30).  
  Generate: `python -c "import secrets; print(secrets.token_hex(32))"`  
- With HTTPS, set **`AUTH_COOKIE_SECURE=1`** so the cookie is marked Secure.
- **Password policy** (5 rules when complexity is on): min length + upper, lower, digit, special — see `password_policy.py`. **`AUTH_MAX_FAILS`** (default 5) then lockout **`AUTH_LOCKOUT_MINUTES`** (default 15). **TOTP MFA** is always required at login.

**HTTPS / WAF / backups (server)**
- Terminate **TLS** at **Nginx** (Let’s Encrypt) and proxy to Streamlit on **127.0.0.1** — example: **`deploy/nginx-https-cloudflare.example.conf`**. Security headers are in that file.
- **Cloudflare** in front of your domain: **SSL Full (strict)**, turn on **WAF** managed rules in the Cloudflare dashboard (not something this app can “toggle” in code).
- **Backups:** run **`scripts/backup_app_state.sh`** on a schedule; copy archives **off** the VPS.

**Closed lid / sleep**
- When your **Mac sleeps**, **Python and Streamlit stop** — auto-trading **cannot** run in the background.
- **Mitigations:** keep the Mac **plugged in**, prevent sleep in *Energy* settings, use **clamshell** mode with external display, or run `start_keep_awake.command`.  
- For trading **while you’re away** without your Mac on, you need a **cloud server** (VPS) or **broker-hosted** automation — not this local app alone.

**iPad**
- The iPad only **views** the dashboard if the Mac is **awake** and serving the page; it doesn’t run the bot.
"""
            )
        st.session_state.theme_dark = st.toggle(
            "Dark theme (TradingView-style)",
            value=bool(st.session_state.get("theme_dark", True)),
            key="ui_theme_dark",
        )
        with st.expander("Signal engine settings", expanded=False):
            st.caption(
                "Adjust thresholds and blending without redeploying: use the settings file in your app folder, "
                "or host an equivalent file online and paste its URL below. Remote profiles refresh automatically; "
                "use **Pull now** for an immediate update."
            )
            st.session_state.brain_config_url = st.text_input(
                "Hosted settings URL (optional)",
                value=str(st.session_state.get("brain_config_url") or ""),
                placeholder="https://example.com/your-settings.json",
                key="brain_url_input",
            )
            c1, c2 = st.columns(2)
            with c1:
                if st.button("Pull brain config now"):
                    st.session_state._brain_refresh_key = int(time.time())
                    st.rerun()
            with c2:
                if st.button("Clear remote URL"):
                    st.session_state.brain_config_url = ""
                    st.rerun()
            bc = get_brain_config()
            st.caption(
                f"Profile: **{bc.get('engine_label') or BRAIN_ENGINE_ID}** · "
                f"Buy threshold ≥ **{bc.get('threshold_buy', 64)}** · "
                f"local copy on disk: **{BRAIN_CONFIG_LOCAL_PATH.name}**"
            )

        st.session_state.max_paper_positions = int(
            st.slider(
                "Max paper positions (auto)",
                1,
                16,
                int(st.session_state.get("max_paper_positions", 8)),
                key="max_paper_pos_slider",
            )
        )
        st.markdown("---")
        st.markdown("### \U0001f4c8 Portfolio")
        st.caption(f"Application data folder: **{APP_DIR.name}/**")
        if st.button("Save paper state now", use_container_width=True):
            save_paper_state_to_disk()
            st.success("Saved.")
        if st.button("Reset paper account", type="secondary", use_container_width=True):
            st.session_state.paper_balance = STARTING_BALANCE
            st.session_state.paper_holdings = {}
            st.session_state._equity_anchor_date = date.today().isoformat()
            st.session_state._equity_anchor_value = STARTING_BALANCE
            save_paper_state_to_disk()
            if EQUITY_HISTORY_PATH.exists():
                EQUITY_HISTORY_PATH.unlink(missing_ok=True)
            st.rerun()

        st.session_state.auto_paper_trades = st.toggle(
            "Auto paper trades (market hours)",
            value=st.session_state.get("auto_paper_trades", True),
        )

        st.session_state.auto_refresh_5m = st.toggle(
            "Auto-refresh page every 1 min (fresh data + signals)",
            value=st.session_state.get("auto_refresh_5m", True),
        )
        if HAS_AUTOREFRESH and st.session_state.get("auto_refresh_5m", True):
            n = st_autorefresh(interval=AUTO_REFRESH_MS, limit=None, key="brain_refresh_v2")
            st.caption(f"Brain refresh cycle: **{n}** · next rerun ≤1m")
        elif not HAS_AUTOREFRESH:
            st.caption("Install the **streamlit-autorefresh** package for automatic one-minute page refresh.")

        st.markdown("---")
        st.markdown("### Watchlist")
        wl = st.session_state.watchlist
        sym_add = st.text_input("Add symbol", placeholder="TSLA").upper().strip()
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Add") and sym_add:
                if sym_add not in wl:
                    wl = wl + [sym_add]
                    st.session_state.watchlist = wl
                    save_paper_state_to_disk()
                    st.rerun()
        with c2:
            if st.button("Clear list") and wl:
                st.session_state.watchlist = []
                save_paper_state_to_disk()
                st.rerun()

        for s in wl[:12]:
            if st.button(s, key=f"wl_{s}", use_container_width=True):
                st.session_state["_quick_symbol"] = s
                st.rerun()

        st.markdown("---")
        if SIGNAL_LOG_PATH.exists():
            with open(SIGNAL_LOG_PATH, "rb") as f:
                st.download_button(
                    "Download signals log (CSV)",
                    f.read(),
                    file_name="signals_log.csv",
                    mime="text/csv",
                    use_container_width=True,
                )


def render_stock_research() -> None:
    st.markdown("<h2>\U0001f50d Stock Research</h2>", unsafe_allow_html=True)

    st.markdown("### \U0001f3c6 Stock of the day")
    st.caption(
        "Set a **next-session % goal**. The app scans your chosen universe, blends **momentum/ATR fit** "
        "with the **ensemble brain** — it does **not** guarantee that return; it picks the strongest *setup vs your goal*."
    )
    s1, s2, s3 = st.columns([1, 1, 2])
    with s1:
        sod_tgt = st.number_input(
            "Tomorrow target (%)",
            min_value=0.25,
            max_value=25.0,
            value=float(st.session_state.get("sod_target_pct", 1.5)),
            step=0.25,
            key="sod_target_pct_input",
        )
        st.session_state.sod_target_pct = sod_tgt
    with s2:
        _umodes = ("watchlist_plus_pool", "watchlist_only", "pool_only")
        _cur_u = str(st.session_state.get("sod_universe", "watchlist_plus_pool"))
        _ui = _umodes.index(_cur_u) if _cur_u in _umodes else 0
        umode = st.selectbox(
            "Scan universe",
            list(_umodes),
            index=_ui,
            format_func=lambda m: {
                "watchlist_plus_pool": "Watchlist + core pool (~40)",
                "watchlist_only": "Watchlist only",
                "pool_only": "Core pool only",
            }[m],
            key="sod_universe_select",
        )
        st.session_state.sod_universe = umode
    with s3:
        run_scan = st.button("Scan & pick best match", type="primary", key="sod_scan_btn")

    _wl_show = _normalize_watchlist(st.session_state.get("watchlist"))
    _nuni = len(_build_scan_universe(str(umode), _wl_show))
    st.caption(
        f"Universe: **{_nuni}** tickers · watchlist: **{len(_wl_show)}** symbol(s). "
        f"Changing **Tomorrow target %** changes the momentum/ATR fit — re-scan to re-rank."
    )
    if str(umode) == "watchlist_only" and len(_wl_show) <= 1:
        st.warning(
            "**Watchlist only** with a single symbol always returns that ticker. "
            "Switch to **Watchlist + core pool** or add more symbols to the sidebar watchlist."
        )

    if run_scan:
        with st.spinner(f"Scanning {_nuni} symbols ({umode})…"):
            res = run_stock_of_day_scan(float(sod_tgt), str(umode), st.session_state.get("watchlist"))
            st.session_state["_sod_result"] = res
        if res is None:
            st.warning("No candidates scored — add symbols to your watchlist or try **Core pool only**.")

    sod_res = st.session_state.get("_sod_result")
    if sod_res:
        st.markdown(
            f'<div class="sod-pick-card">'
            f'<div class="sod-pick-title">Pick: <span class="sod-sym">{html.escape(sod_res["symbol"])}</span> '
            f'· score {float(sod_res["pick_score"]):.1f}/100</div>'
            f'<div class="sod-sub">Quick: {float(sod_res["quick_score"]):.1f} · TS-style MTF/structure: '
            f'{float(sod_res.get("ts_layer_score", 0) or 0):.1f} · '
            f'universe {int(sod_res["scanned"])} · scored {int(sod_res.get("ranked_count", sod_res["scanned"]))}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )
        with st.expander("Why this pick (summary)", expanded=True):
            for line in sod_res.get("reasons", [])[:14]:
                st.markdown(f"• {html.escape(str(line))}")
        ru = sod_res.get("runner_up") or []
        if ru:
            st.caption("Runners-up: " + ", ".join(f"{a} ({b})" for a, b in ru))
        if st.button("Load this symbol in Research", key="sod_load_sym"):
            st.session_state["_quick_symbol"] = sod_res["symbol"]
            st.rerun()
    elif not sod_res:
        st.caption("Run a scan to see a ranked pick vs your target %.")

    st.markdown("---")

    qsym = st.session_state.pop("_quick_symbol", None)
    default_sym = qsym or ""

    search_col1, search_col2 = st.columns([4, 1])
    with search_col1:
        raw = st.text_input(
            "Symbol",
            value=default_sym,
            placeholder="e.g. AAPL, TSLA, MSFT",
            key="stock_search_input",
            label_visibility="collapsed",
        )
    stock_symbol = (raw or "").upper().strip()

    if not stock_symbol:
        st.info("Enter a symbol above, or pick one from the **sidebar watchlist**.")
        return

    st.markdown("#### Chart range")
    st.caption(
        "Choose how much history to load. **Technicals, the quote below, and the AI brain** all match this range."
    )
    tf_keys = list(TIMEFRAME_MAP.keys())
    _cur_tf = st.session_state.get("selected_tf", "1M")
    if _cur_tf not in tf_keys:
        _cur_tf = "1M"
        st.session_state.selected_tf = _cur_tf
    tf_col, style_col = st.columns([2, 1])
    with tf_col:
        selected_tf = st.selectbox(
            "Timeframe",
            options=tf_keys,
            index=tf_keys.index(_cur_tf),
            key="research_tf_select",
            label_visibility="collapsed",
        )
        st.session_state.selected_tf = selected_tf
    with style_col:
        st.session_state.chart_style = st.selectbox(
            "Style",
            ["candles", "line"],
            index=["candles", "line"].index(st.session_state.get("chart_style", "candles")),
            label_visibility="collapsed",
            key="chart_style_pick",
        )

    show_ma = st.checkbox("Show MA20 on chart", value=True, key="show_ma20")

    chart_period = TIMEFRAME_MAP[selected_tf]

    try:
        with st.spinner(f"Loading {stock_symbol} — {selected_tf} ({chart_period})…"):
            hist_data = fetch_history(stock_symbol, chart_period)

        if hist_data.empty:
            st.error("No historical data found for that symbol.")
            return

        current_price = float(hist_data["Close"].iloc[-1])
        chart_data = hist_data

        company_name = fetch_company_name(stock_symbol)
        safe_company = html.escape(company_name or stock_symbol)
        safe_symbol = html.escape(stock_symbol)

        fund = fetch_fundamentals(stock_symbol)
        cap = fund.get("Market cap", "—")

        st.markdown(f"### {safe_company} ({safe_symbol})", unsafe_allow_html=True)
        st.caption(
            f"Active range **{selected_tf}** (Yahoo: {chart_period}) — chart, quote, technicals, and brain use this window."
        )

        window_ret_pct = period_return_pct(hist_data)
        mstat = "\U0001f7e2 Market open" if is_market_open() else "\U0001f534 Market closed"

        st.markdown(
            tradingview_quote_strip_html(
                stock_symbol,
                company_name or stock_symbol,
                chart_data,
                hist_data,
                market_cap=str(cap),
                session_label=mstat,
                timeframe_label=str(selected_tf),
                period_return_pct=window_ret_pct,
            ),
            unsafe_allow_html=True,
        )
        if HAS_AUTOREFRESH and st_autorefresh is not None:
            if os.environ.get("PRO_STACK_REALTIME_POLL", "").strip().lower() in ("1", "true", "yes"):
                st_autorefresh(interval=15_000, limit=None, key=f"pro_stack_rt_{stock_symbol}_{selected_tf}")

        with st.expander("Professional stack — live quotes & deployment", expanded=False):
            ps = detect_status()
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.caption("Alpaca API")
                st.markdown("**on**" if ps.alpaca_rest else "**off**")
            with c2:
                st.caption("Polygon")
                st.markdown("**on**" if ps.polygon else "**off**")
            with c3:
                st.caption("Finnhub")
                st.markdown("**on**" if ps.finnhub else "**off**")
            with c4:
                st.caption("Realtime poll")
                st.markdown("**15s**" if ps.realtime_polling else "off")
            snap = professional_snapshot(stock_symbol)
            for line in format_snapshot_for_ui(snap):
                st.markdown(line)
            st.caption("Honest limits: colocation, DMA, Bloomberg, full L2 book — not included; use broker + vendor APIs.")
            with st.popover("Deploy notes"):
                st.text(DEPLOY_NOTES)

        with st.expander("VIX & broad market (optional)", expanded=False):
            try:
                mx = fetch_macro_context()
                vix_d = mx.get("vix") or {}
                spy_d = mx.get("spy") or {}
                qqq_d = mx.get("qqq") or {}
                c1, c2, c3 = st.columns(3)
                with c1:
                    if vix_d.get("last") is not None:
                        st.metric("VIX", f"{vix_d['last']:.2f}", f"{vix_d.get('d1_pct', 0):+.2f}% 1d")
                with c2:
                    if spy_d.get("last") is not None:
                        st.metric("SPY", f"{spy_d['last']:.2f}", f"{spy_d.get('d1_pct', 0):+.2f}% 1d")
                with c3:
                    if qqq_d.get("last") is not None:
                        st.metric("QQQ", f"{qqq_d['last']:.2f}", f"{qqq_d.get('d1_pct', 0):+.2f}% 1d")
            except Exception:
                st.caption("Market context unavailable.")

        vd = vital_digest_html(fund)
        if vd:
            st.markdown(vd.replace("$", "&#36;"), unsafe_allow_html=True)

        with st.expander("Fundamentals snapshot", expanded=False):
            if fund:
                fcols = st.columns(3)
                items = list(fund.items())
                for i, (k, v) in enumerate(items):
                    with fcols[i % 3]:
                        st.caption(k)
                        st.markdown(f"**{v}**")
            else:
                st.caption("No fundamentals returned (illiquid or delisted names sometimes fail).")

        with st.expander("Analyst / estimates (Yahoo Finance data)", expanded=False):
            an = fetch_analyst_snapshot(stock_symbol)
            if an:
                ac1, ac2, ac3 = st.columns(3)
                with ac1:
                    st.metric("Target (mean)", an.get("target_mean") or "—")
                with ac2:
                    st.metric("Analysts", an.get("num_analysts") or "—")
                with ac3:
                    st.caption("Recommendation")
                    st.markdown(f"**{an.get('recommendation') or '—'}**")
                if an.get("target_high") or an.get("target_low"):
                    st.caption(f"High / Low target: {an.get('target_high')} / {an.get('target_low')}")
            else:
                st.caption("No analyst snapshot available.")

        with st.expander("Multi-timeframe context", expanded=False):
            mtf = mtf_snapshot(stock_symbol)
            if mtf:
                for lbl, row in mtf.items():
                    rsi = row.get("rsi14")
                    rsi_s = f" · RSI {rsi}" if rsi is not None else ""
                    st.markdown(
                        f"• **{html.escape(lbl)}**: range **{row.get('range_pct', 0):+.2f}%**{rsi_s}"
                    )
            else:
                st.caption("MTF data not available.")

        if not chart_data.empty:
            use_pro = st.checkbox(
                "Pro chart: Bollinger, RSI, MACD, volume, rough S/R levels",
                value=True,
                key="use_pro_research_chart",
            )
            nb = len(chart_data)
            _urev = f"{stock_symbol}_{selected_tf}_{nb}"
            if use_pro and st.session_state.chart_style == "candles":
                fig = figure_pro_chart(
                    chart_data,
                    stock_symbol,
                    show_ma=show_ma and nb >= 5,
                    show_bb=nb >= 20,
                    show_rsi=nb > 16,
                    show_macd=nb > 32,
                    show_auto_levels=nb >= 5,
                    dark=True,
                )
            else:
                fig = figure_price_chart(
                    chart_data,
                    stock_symbol,
                    st.session_state.chart_style,
                    show_ma,
                    dark=True,
                )
            try:
                fig.update_layout(uirevision=_urev)
            except Exception:
                pass
            st.plotly_chart(
                fig,
                use_container_width=True,
                config=PLOTLY_CHART_CONFIG,
                key=f"research_chart_{stock_symbol}_{selected_tf}",
            )

        st.markdown("#### Technicals")
        st.caption(
            f"{len(hist_data)} bars · range **{selected_tf}** ({chart_period}) · indicators use this window only"
        )
        indicators = get_10_key_indicators(hist_data, current_price)
        if indicators:
            ind_cols = st.columns(5)
            items = list(indicators.items())
            for i in range(5):
                with ind_cols[i]:
                    for j in range(2):
                        idx = i + j * 5
                        if idx < len(items):
                            key, val = items[idx]
                            st.markdown(
                                f"""
                                <div class="metric-box">
                                    <div class="metric-label">{html.escape(str(key))}</div>
                                    <div class="metric-value">{html.escape(str(val))}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

        st.markdown("---")
        rich_news: list[dict[str, Any]] = []
        try:
            rich_news = get_stock_news_rich(stock_symbol, company_name, max_results=18)
        except Exception:
            rich_news = []
        news_titles_for_brain = [str(r.get("title", "")) for r in rich_news if r.get("title")]
        verdict, confidence, reasons = ensemble_predict(
            stock_symbol,
            hist_data,
            current_price,
            indicators,
            news_titles=news_titles_for_brain or None,
        )

        _bc_rep = get_brain_config()
        _prof_on = bool(_bc_rep.get("professional_presentation", True))
        if _prof_on:
            _pr = build_professional_report(
                verdict,
                confidence,
                reasons,
                len(hist_data),
                indicators,
                len(news_titles_for_brain),
                threshold_buy=int(_bc_rep.get("threshold_buy", 64)),
                threshold_dont=int(_bc_rep.get("threshold_dont", 36)),
            )
            st.markdown("#### Institutional-style signal report")
            pr1, pr2, pr3 = st.columns([1, 2, 2])
            with pr1:
                st.metric("Setup grade", _pr["grade_code"])
            with pr2:
                st.markdown(f"**{_pr['grade_label']}**")
            with pr3:
                st.caption(PRO_DISCLAIMER_SHORT)
            for _w in _pr["warnings"]:
                st.warning(_w)
            with st.expander("Data quality checklist", expanded=False):
                for _name, _ok in _pr["checklist"]:
                    st.markdown(f"{'✅' if _ok else '⚠️'} {_name}")

        snap_key = f"_sig_snap_{stock_symbol}"
        snap = (verdict, confidence, round(current_price, 4))
        if st.session_state.get(snap_key) != snap:
            st.session_state[snap_key] = snap
            log_signal_row(stock_symbol, verdict, confidence, current_price, reasons)

        vcol1, vcol2 = st.columns([1, 2])
        with vcol1:
            if verdict == "BUY":
                st.markdown(
                    f'<div class="buy-verdict">\u2705 {html.escape(verdict)}</div>',
                    unsafe_allow_html=True,
                )
            elif verdict == "DON'T BUY":
                st.markdown(
                    f'<div class="dont-verdict">\u274c {html.escape(verdict)}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="hold-verdict">\u26a0\ufe0f HOLD / WAIT</div>',
                    unsafe_allow_html=True,
                )
            st.progress(confidence / 100.0)
            st.caption(f"Score: **{confidence}** / 100")

        with vcol2:
            st.markdown("**Why?**")
            for r in reasons:
                st.markdown(f"• {html.escape(r)}")

        with st.expander("The 12 discipline pillars + five entry patterns (reference)", expanded=False):
            st.markdown(TWELVE_PILLARS_MARKDOWN)

        pn = pattern_and_structure_notes(hist_data, current_price)
        if pn:
            with st.expander("Structure & pattern notes (heuristic)", expanded=False):
                for p in pn:
                    st.markdown(f"• {html.escape(p)}")

        with st.expander("TrendSpider-style layer (MTF · structure · RSI/MACD · tape)", expanded=False):
            spy_6m = _yf_history_scan("SPY", "6mo")
            hw = fetch_weekly_history(stock_symbol)
            ts_sc, ts_rs, ts_comp = trend_spider_layer_score(
                hist_data,
                hw,
                spy_6m,
                target_pct=float(st.session_state.get("sod_target_pct", 1.5)),
            )
            st.caption(
                "Automated technical confluence (like TrendSpider’s multi-timeframe + pattern ideas): "
                "not the same engine, heuristic only."
            )
            m1, m2, m3, m4, m5 = st.columns(5)
            with m1:
                st.metric("Composite", f"{ts_sc:.1f}")
            with m2:
                st.metric("MTF", f"{ts_comp.get('mtf', 0):.1f}")
            with m3:
                st.metric("Structure", f"{ts_comp.get('structure', 0):.1f}")
            with m4:
                st.metric("RSI/MACD", f"{ts_comp.get('rsi_macd', 0):.1f}")
            with m5:
                st.metric("Liquidity", f"{ts_comp.get('liquidity', 0):.1f}")
            for line in ts_rs[:14]:
                st.markdown(f"• {html.escape(line)}")

        _wf_bt = run_ensemble_walkforward_backtest(stock_symbol, hist_data)

        with st.expander("Historical performance simulation", expanded=False):
            st.caption(
                "Samples past sessions where the model would have signaled **Buy**, then measures **closing** "
                "performance over a fixed forward window. Illustrative only—not a full exchange simulator."
            )
            _wf_cfg = get_brain_config()
            st.caption(
                f"Simulation layout: **{int(_wf_cfg.get('walk_forward_horizon_bars', 5))}**-bar forward window · "
                f"sampling every **{int(_wf_cfg.get('walk_forward_step', 5))}** bars · "
                f"up to **{int(_wf_cfg.get('walk_forward_max_signals', 48))}** events · "
                f"history begins at bar **{int(_wf_cfg.get('walk_forward_start_bar', 55))}**."
            )
            bt = _wf_bt
            if bt is None:
                st.caption("Not enough bars for a sample backtest.")
            elif int(bt.get("n_signals", 0)) == 0:
                st.info(bt.get("message", "No signals."))
            else:
                b1, b2, b3 = st.columns(3)
                with b1:
                    st.metric("Sampled BUY signals", int(bt["n_signals"]))
                with b2:
                    st.metric("Win rate (fwd > 0)", f"{float(bt['win_rate_pct']):.1f}%")
                with b3:
                    st.metric(
                        f"Avg {int(bt['horizon_bars'])}-bar fwd return",
                        f"{float(bt['avg_fwd_return_pct']):.2f}%",
                    )
                if "sharpe_like" in bt:
                    b4, b5, b6 = st.columns(3)
                    with b4:
                        st.metric("Sharpe ratio (approx.)", f"{float(bt['sharpe_like']):.2f}")
                    with b5:
                        st.metric("Sortino ratio (approx.)", f"{float(bt.get('sortino_like', 0)):.2f}")
                    with b6:
                        st.metric("Profit factor", f"{float(bt['profit_factor']):.2f}")
                    b7, b8, b9 = st.columns(3)
                    with b7:
                        st.metric("Max DD on trade path", f"{float(bt['max_drawdown_pct']):.1f}%")
                    with b8:
                        st.metric("Max loss streak", int(bt.get("max_loss_streak", 0)))
                    with b9:
                        st.metric("Max win streak", int(bt.get("max_win_streak", 0)))
                    u1, u2, u3, u4, u5, u6 = st.columns(6)
                    with u1:
                        st.metric("Ulcer index", f"{float(bt.get('ulcer_index', 0)):.2f}")
                    with u2:
                        st.metric("Calmar-like", f"{float(bt.get('calmar_like', 0)):.2f}")
                    with u3:
                        st.metric("Recovery factor", f"{float(bt.get('recovery_factor', 0)):.2f}")
                    with u4:
                        st.metric("Omega ratio", f"{float(bt.get('omega_ratio', 0)):.2f}")
                    with u5:
                        st.metric("Return skew", f"{float(bt.get('return_skewness', 0)):.2f}")
                    with u6:
                        traw = bt.get("tail_ratio_p95_over_abs_p5")
                        st.metric(
                            "Tail asymmetry",
                            f"{float(traw):.2f}" if traw is not None else "—",
                        )
                    st.caption(
                        f"Compound path return: **{float(bt.get('compound_return_pct', 0)):.3f}%** · "
                        f"expectancy (mean fwd %): **{float(bt.get('expectancy_pct', 0)):.3f}%** · "
                        f"largest win **{float(bt.get('largest_win_pct', 0)):.2f}%** · "
                        f"largest loss **{float(bt.get('largest_loss_pct', 0)):.2f}%**. "
                        "Labels are approximate and not a substitute for out-of-sample validation."
                    )
                    tr = bt.get("trade_returns_pct") or []
                    _bc_mc = get_brain_config()
                    n_sims = max(100, min(50_000, int(_bc_mc.get("monte_carlo_sims", 2000))))
                    raw_bl = int(_bc_mc.get("monte_carlo_block_len", 5))
                    block_len = max(1, min(max(1, len(tr) - 1), raw_bl))
                    _seed_raw = _bc_mc.get("monte_carlo_seed", 42)
                    mc_seed: int | None
                    if _seed_raw is None or (isinstance(_seed_raw, str) and _seed_raw.strip().lower() in ("", "null", "none", "random")):
                        mc_seed = None
                    else:
                        mc_seed = int(_seed_raw)
                    need_n = block_len + 1
                    mc = (
                        monte_carlo_bootstrap_returns(tr, n_sims=n_sims, block_len=block_len, seed=mc_seed)
                        if len(tr) >= need_n
                        else {"ok": False}
                    )
                    if mc.get("ok"):
                        st.markdown("**Scenario stress test (resampled returns)**")
                        st.caption(
                            f"**{n_sims:,}** alternative paths · **{block_len}**-trade blocks · "
                            f"sampling: **{'fixed (reproducible)' if mc_seed is not None else 'randomized'}**"
                        )
                        m1, m2, m3 = st.columns(3)
                        with m1:
                            st.metric(
                                "Terminal P&L % (p5 · p50 · p95)",
                                f"{mc['terminal_pnl_pct_p5']} / {mc['terminal_pnl_pct_p50']} / {mc['terminal_pnl_pct_p95']}",
                            )
                        with m2:
                            st.metric("Sim max DD % (median)", f"{mc['max_dd_pct_p50']:.1f}")
                        with m3:
                            st.metric("Sim max DD % (p95)", f"{mc['max_dd_pct_p95']:.1f}")
                        st.caption(
                            "Preserves some realism in how wins and losses cluster; still not a substitute for "
                            "tick-accurate or venue-specific backtesting."
                        )

        _bc_elite = get_brain_config()
        if bool(_bc_elite.get("elite_max_stack_ui", True)):
            with st.expander("Portfolio & risk analytics", expanded=False):
                st.caption(ELITE_CEILING_NOTE)
                st.markdown("**Included here · what institutions still purchase separately**")
                for row in get_elite_manifest():
                    st.markdown(
                        f"• **{row['area']}** — {row['in_app']} · "
                        f"*Typically external:* {row['vendor']}"
                    )

                _beta_pd = str(_bc_elite.get("elite_beta_period") or "1y").strip() or "1y"
                _bm = str(_bc_elite.get("elite_beta_benchmark") or "SPY").strip().upper() or "SPY"
                st.markdown(f"**Sensitivity vs {_bm} · {_beta_pd} window · daily closes**")
                with st.spinner("Estimating benchmark sensitivity…"):
                    _beta_val = beta_vs_benchmark(stock_symbol, benchmark=_bm, period=_beta_pd)
                if _beta_val is not None:
                    st.metric("Benchmark beta", f"{_beta_val:.3f}")
                else:
                    st.caption("Not enough overlapping history to estimate sensitivity.")

                _corr_pd = str(_bc_elite.get("correlation_matrix_period") or "3mo").strip() or "3mo"
                wl_syms = list(
                    dict.fromkeys(
                        [stock_symbol]
                        + [str(x).strip().upper() for x in (_normalize_watchlist(st.session_state.get("watchlist")) or [])]
                    )
                )[:16]
                if len(wl_syms) >= 2:
                    st.markdown(f"**Watchlist correlation · daily returns · {_corr_pd} window**")
                    with st.spinner("Building correlation matrix…"):
                        cm = correlation_matrix(wl_syms, period=_corr_pd)
                    if cm is not None and not cm.empty:
                        st.dataframe(cm.round(3), use_container_width=True)
                    else:
                        st.caption("Correlation could not be computed for this group—check symbols and data availability.")
                else:
                    st.caption("Add more symbols to your sidebar watchlist to compare co-movement.")

                st.markdown("**Position size from risk budget**")
                rs1, rs2, rs3, rs4 = st.columns(4)
                with rs1:
                    acct = st.number_input("Account $", min_value=100.0, value=25000.0, step=500.0, key="elite_acct")
                with rs2:
                    rpct = st.number_input("Risk % per trade", min_value=0.01, max_value=5.0, value=0.5, step=0.05, key="elite_risk_pct")
                with rs3:
                    ent = st.number_input("Entry", min_value=0.01, value=float(current_price), format="%.4f", key="elite_entry")
                with rs4:
                    stp = st.number_input("Stop", min_value=0.01, value=float(current_price) * 0.97, format="%.4f", key="elite_stop")
                sh, msg = risk_position_shares(acct, rpct, ent, stp)
                if msg:
                    st.caption(msg)
                elif sh > 0:
                    st.caption(f"Suggested whole-share size (rounded down): **{sh:,}**")
                else:
                    st.caption("Increase risk budget or widen stop to reach a one-share position.")

                if _wf_bt and int(_wf_bt.get("n_signals", 0)) > 0:
                    tr2 = _wf_bt.get("trade_returns_pct") or []
                    wins = [x for x in tr2 if x > 0]
                    losses = [x for x in tr2 if x <= 0]
                    if wins and losses:
                        aw = sum(wins) / len(wins)
                        al = abs(sum(losses) / len(losses))
                        wr = len(wins) / len(tr2)
                        k = kelly_criterion(wr, aw, al)
                        st.markdown("**Sizing hint from historical sample (not live edge)**")
                        if k is not None:
                            st.caption(
                                f"Win rate **{wr * 100:.1f}%** · average win **{aw:.3f}%** · average loss **{al:.3f}%** · "
                                f"theoretical full fraction **{k:.3f}** — in practice use a **small fraction** of this."
                            )
                        else:
                            st.caption("Not enough winning and losing trades in the sample to derive a sizing hint.")

        with st.expander("Session context (intraday)", expanded=False):
            _bc_iv = get_brain_config()
            _i1m = bool(_bc_iv.get("intraday_fetch_1m", True))
            st.caption(
                "Five-minute bars with optional one-minute detail when enabled in settings. "
                "Figures are delayed retail feeds—gap and volume context are **proxies**, not exchange-official prints."
            )
            iv = _intraday_session_summary(stock_symbol, include_1m=_i1m)
            if iv and int(iv.get("bars", 0)) > 0:
                m1, m2, m3, m4 = st.columns(4)
                with m1:
                    st.metric("5m bars (window)", int(iv.get("bars", 0)))
                with m2:
                    st.metric("Last vs VWAP", f"{float(iv.get('last_vs_vwap_pct', 0)):+.2f}%")
                with m3:
                    st.metric("OR high (proxy)", f"{float(iv.get('opening_range_high', 0)):.2f}")
                with m4:
                    st.metric("OR low (proxy)", f"{float(iv.get('opening_range_low', 0)):.2f}")
                if iv.get("opening_range_15m_high") is not None:
                    m5, m6 = st.columns(2)
                    with m5:
                        st.metric("Last session OR15m high", f"{float(iv.get('opening_range_15m_high', 0)):.2f}")
                    with m6:
                        st.metric("Last session OR15m low", f"{float(iv.get('opening_range_15m_low', 0)):.2f}")
                if iv.get("gap_pct_vs_prior_close") is not None:
                    g1, g2, g3, g4 = st.columns(4)
                    with g1:
                        st.metric("Gap vs prior close", f"{float(iv.get('gap_pct_vs_prior_close', 0)):+.2f}%")
                    with g2:
                        st.metric("Last session H/L", f"{float(iv.get('last_session_high', 0)):.2f} / {float(iv.get('last_session_low', 0)):.2f}")
                    with g3:
                        rv = iv.get("rvol_vs_prior_days")
                        st.metric("RVOL vs prior days", f"{float(rv):.2f}" if rv is not None else "—")
                    with g4:
                        st.metric("Session range %", f"{float(iv.get('last_session_range_pct', 0)):.2f}%")
                if _i1m and iv.get("bars_1m"):
                    st.markdown("**1m tail (Yahoo-limited)**")
                    z1, z2, z3 = st.columns(3)
                    with z1:
                        st.metric("1m bars", int(iv.get("bars_1m", 0)))
                    with z2:
                        st.metric("Last 1m close", f"{float(iv.get('last_1m_close', 0)):.4f}")
                    with z3:
                        lr = iv.get("last_1m_return_pct")
                        st.metric("Last 1m return", f"{float(lr):+.3f}%" if lr is not None else "—")
                    if iv.get("or5_1m_high") is not None:
                        st.caption(
                            f"First 5×1m OR: **{iv.get('or5_1m_high')}** / **{iv.get('or5_1m_low')}** · "
                            f"{iv.get('note_1m', '')}"
                        )
                st.caption(f"VWAP proxy (tail): **{iv.get('vwap_session_proxy', '—')}**")
                if iv.get("note"):
                    st.caption(str(iv["note"]))
            else:
                st.caption((iv or {}).get("note", "No intraday data for this symbol right now."))

        _bc_shop = get_brain_config()
        if bool(_bc_shop.get("pro_shopping_list_ui", True)):
            with st.expander("What professionals typically pay for", expanded=False):
                st.caption(
                    "What you typically **purchase** outside this app: data feeds, broker tiers, platforms, and desk setup. "
                    "Prices change—verify with vendors."
                )
                st.markdown(PRO_DAY_TRADER_SHOPPING_LIST)

        with st.expander("Platform scope & connections", expanded=False):
            st.markdown(MANIFEST_MARKDOWN)
            st.markdown("**Optional data & trading connections**")
            st.caption("Credentials are never displayed—only whether an integration appears configured.")
            for _lbl, _st in env_status_display_rows():
                st.markdown(f"• **{_lbl}:** {_st}")

        with st.expander("Price & score alerts (this device)", expanded=False):
            st.caption(
                "Rules are evaluated in your browser session and saved **only on this device**—no cloud sync."
            )
            active = list_active_alerts(stock_symbol, current_price, confidence)
            if active:
                for line in active:
                    st.warning(line)
            else:
                st.caption("No rules match the current price/score.")
            existing = load_alerts()
            if existing:
                st.markdown("**Saved rules**")
                for j, rule in enumerate(existing):
                    st.text(f"{rule.get('symbol')} | {rule.get('kind')} | {rule.get('threshold')}")
            with st.form("add_price_alert"):
                rule_kind = st.selectbox("Condition", ["price_above", "price_below", "score_above"], key="pa_kind")
                rule_thr = st.number_input("Threshold", value=float(current_price), key="pa_thr")
                if st.form_submit_button("Add rule for this symbol"):
                    alerts = load_alerts()
                    alerts.append(
                        {"symbol": stock_symbol.upper(), "kind": rule_kind, "threshold": float(rule_thr)}
                    )
                    save_alerts(alerts)
                    st.success("Saved. Revisit this tab when the symbol loads to see matches.")
                    st.rerun()

        st.markdown("---")
        st.markdown("#### \U0001f4f0 News")

        try:
            rich = rich_news if rich_news else get_stock_news_rich(stock_symbol, company_name, max_results=18)
            breaking = [r for r in rich if r.get("breaking")]
            if breaking:
                top = breaking[0]
                st.markdown(
                    news_breaking_banner_html(
                        str(top["title"]), str(top["link"]), str(top["source"])
                    ).replace("$", "&#36;"),
                    unsafe_allow_html=True,
                )
            for r in rich[:12]:
                st.markdown(
                    news_card_html(
                        str(r["title"]),
                        str(r["link"]),
                        str(r["source"]),
                        breaking=bool(r.get("breaking")),
                    ).replace("$", "&#36;"),
                    unsafe_allow_html=True,
                )
            if not rich:
                st.info("No news found right now.")
        except Exception as e:
            st.warning(f"News not loading right now: {e}")

        st.markdown("#### Manual paper trade (this symbol)")
        m1, m2, m3 = st.columns([1, 1, 2])
        with m1:
            pq = st.number_input("Shares", min_value=1, value=1, key=f"man_qty_{stock_symbol}")
        with m2:
            if st.button("Buy (paper)", key=f"pbuy_{stock_symbol}"):
                cost = int(pq) * current_price
                if st.session_state.paper_balance >= cost:
                    st.session_state.paper_balance -= cost
                    prev = st.session_state.paper_holdings.get(stock_symbol, {})
                    old_sh = int(prev.get("shares", 0))
                    old_cost = float(prev.get("buy_price", current_price)) * old_sh if old_sh else 0
                    new_sh = old_sh + int(pq)
                    new_avg = (old_cost + cost) / new_sh if new_sh else current_price
                    st.session_state.paper_holdings[stock_symbol] = {
                        "shares": new_sh,
                        "buy_price": new_avg,
                        "buy_date": datetime.now().strftime("%Y-%m-%d %H:%M"),
                        "reason": f"Manual buy {pq} @ ~${current_price:.2f}",
                    }
                    save_paper_state_to_disk()
                    st.success(f"Bought {pq} shares (paper).")
                    st.rerun()
                else:
                    st.error("Insufficient paper cash.")
        with m3:
            if st.button("Sell all (paper)", key=f"psell_{stock_symbol}"):
                if stock_symbol in st.session_state.paper_holdings:
                    sh = st.session_state.paper_holdings[stock_symbol]["shares"]
                    st.session_state.paper_balance += sh * current_price
                    del st.session_state.paper_holdings[stock_symbol]
                    save_paper_state_to_disk()
                    st.success(f"Sold {sh} shares (paper).")
                    st.rerun()
                else:
                    st.warning("No position in this symbol.")

        if is_market_open():
            trade_msg = ai_paper_trading_decision(
                stock_symbol, hist_data, current_price, indicators, verdict, confidence
            )
            if trade_msg:
                if any(
                    x in trade_msg
                    for x in ("Daily loss limit", "No cash", "Max positions")
                ):
                    st.warning(f"\U0001f916 Auto paper: {trade_msg}")
                else:
                    st.success(f"\U0001f916 Auto paper: {trade_msg}")

        if st.session_state.live_trading_active and st.session_state.broker_connected:
            live_msg = ai_live_trading_decision(
                stock_symbol, current_price, verdict, confidence, indicators
            )
            if live_msg:
                st.info(f"\u26a1 Live: {live_msg}")

    except Exception as e:
        st.error(f"Error: {e!s}")


def render_paper_account() -> None:
    st.markdown("<h2>\U0001f4ca Paper portfolio</h2>", unsafe_allow_html=True)
    update_paper_account_pnl()

    with st.expander("Will paper auto-trading run tomorrow? (read this)", expanded=False):
        st.markdown(
            """
**This app is not a 24/7 cloud bot.** Paper auto-trades only when **all** of these are true:

1. **Streamlit is running** on your Mac (`streamlit run app.py`) — if you quit Terminal or sleep the Mac, nothing trades.
2. **Research tab** has a **symbol loaded** (auto-trades are evaluated there when the page refreshes during market hours).
3. **US stock market is open** (Mon–Fri, ~9:30–16:00 Eastern), per the app’s clock.
4. **Auto paper trades** is **ON** in the sidebar.
5. The **ensemble score** crosses your brain thresholds (see `brain_config` / sidebar).

So: **tomorrow it will only “trade” if you leave the server running and interact with Research during the session** (or use auto-refresh and keep the process alive). For **hands-off daily scanning** of many tickers, use a separate **headless** script (e.g. your `mac_ai_paper_trader/main.py` style loop) instead of this browser UI.

**Bloomberg-style terminals** use proprietary data feeds, compliance, execution algos, and human research — that code is not public and cannot be pasted here. The **`brain_config.institutional_preset.json`** file is a **stricter open-source-style** profile you can enable; it improves discipline, not omniscience.
            """
        )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Cash", f"${st.session_state.paper_balance:,.2f}")
    with col2:
        tv = portfolio_total_value()
        st.metric("Total value", f"${tv:,.2f}")
    with col3:
        st.metric(
            "All-time P&L",
            f"${st.session_state.all_time_pnl:,.2f}",
            delta=f"{(st.session_state.all_time_pnl / STARTING_BALANCE) * 100:.1f}%",
        )
    with col4:
        st.metric("Today's P&L", f"${st.session_state.daily_pnl:+,.2f}")

    hist = load_equity_history()
    if len(hist) >= 2:
        st.markdown("#### Equity curve (saved daily)")
        hdf = pd.DataFrame(hist)
        hdf["d"] = pd.to_datetime(hdf["d"])
        st.line_chart(hdf.set_index("d")["v"])

    st.markdown("#### Performance (placeholders)")
    gain_cols = st.columns(4)
    with gain_cols[0]:
        st.metric("Weekly", f"${st.session_state.weekly_pnl:+.2f}")
    with gain_cols[1]:
        st.metric("Monthly", f"${st.session_state.monthly_pnl:+.2f}")
    with gain_cols[2]:
        st.metric("Yearly", f"${st.session_state.yearly_pnl:+.2f}")
    with gain_cols[3]:
        st.metric("All time", f"${st.session_state.all_time_pnl:+.2f}")

    target_col1, target_col2 = st.columns([1, 3])
    with target_col1:
        st.markdown("**Position risk (% of cash):**")
    with target_col2:
        target_input = st.number_input(
            "",
            value=float(st.session_state.target_daily_gain),
            min_value=0.5,
            max_value=10.0,
            step=0.5,
            label_visibility="collapsed",
            key="target_gain",
        )
        if target_input != st.session_state.target_daily_gain:
            st.session_state.target_daily_gain = target_input
            save_paper_state_to_disk()
        st.caption("Auto-buy sizing uses this % of cash (max 25% per trade).")

    st.markdown("#### Holdings")
    if st.session_state.paper_holdings:
        for sym, data in st.session_state.paper_holdings.items():
            current_p = get_latest_price(sym)
            st.markdown(holding_card_html(sym, data, current_p), unsafe_allow_html=True)
    else:
        st.info("No holdings yet — use **Research** to trade or enable auto trades.")

    st.markdown("#### Notes")
    if st.session_state.paper_holdings:
        for sym, data in st.session_state.paper_holdings.items():
            st.markdown(f"• **{html.escape(sym)}**: {html.escape(str(data['reason']))}")
    else:
        st.caption("—")


def render_broker_section() -> None:
    st.markdown("<h2>\U0001f517 Live broker</h2>", unsafe_allow_html=True)
    st.markdown(
        """
<div style="background:white; border-radius:12px; padding:20px; border:1px solid #E2E8F0;">
    <p style="color:#1A365D;"><strong>Money safety:</strong> This app only sends <strong>stock buy/sell</strong> orders to your broker.
    It cannot move cash to another bank or “wire” funds — that happens only in your broker’s website or app (with their own logins and checks).
    Never give your login codes, API keys, or passwords to anyone who contacts you (scammers impersonate support).</p>
    <p style="color:#1A365D;">Treat API keys like passwords. Enable <strong>BROKER_ORDER_TOTP</strong> in production so every manual order needs your authenticator app.</p>
</div>
""",
        unsafe_allow_html=True,
    )

    broker = st.selectbox("Broker", ["Alpaca", "Fidelity", "Robinhood", "Interactive Brokers"])
    use_live_keys = st.toggle("LIVE Alpaca (not paper API)", value=False)
    api_key = st.text_input("API key", type="password")
    api_secret = st.text_input("API secret", type="password")

    if st.button("Connect"):
        if not api_key or not api_secret:
            st.error("Enter key and secret.")
        else:
            api, result = connect_broker(broker, api_key, api_secret, live=use_live_keys)
            if api is not None and isinstance(result, dict):
                st.session_state.broker_connected = True
                st.session_state.broker_api = api
                st.session_state.broker_cash = result["cash"]
                st.session_state.broker_buying_power = result["buying_power"]
                st.success(
                    f"\u2705 {broker} | {result['status']} | "
                    f"Cash ${result['cash']:,.2f} | BP ${result['buying_power']:,.2f}"
                )
            else:
                st.session_state.broker_connected = False
                st.session_state.broker_api = None
                st.session_state.broker_cash = 0.0
                st.session_state.broker_buying_power = 0.0
                st.error(str(result))

    st.markdown("#### \u26a1 Live trading")
    live_toggle = st.toggle("AI live trading", value=st.session_state.live_trading_active)

    if live_toggle != st.session_state.live_trading_active:
        if live_toggle:
            if not st.session_state.broker_connected:
                st.session_state.live_trading_active = False
                st.warning("\u26a0\ufe0f Connect broker first.")
            else:
                st.session_state.live_trading_active = True
                st.success("\U0001f7e2 Live trading on")
                st.balloons()
        else:
            st.session_state.live_trading_active = False
            st.warning("\U0001f534 Live trading off")

    if st.session_state.live_trading_active and st.session_state.broker_connected:
        st.info(
            "\U0001f916 **Research** tab: auto-live buys use vol-aware size, VIX tone, daily cap, and per-symbol cooldown."
        )

    with st.expander("Auto-live guardrails (smarter sizing)", expanded=False):
        st.session_state.live_min_confidence = int(
            st.slider(
                "Minimum score to auto-buy",
                58,
                92,
                int(st.session_state.get("live_min_confidence", 74)),
                help="Higher = fewer but pickier trades.",
                key="live_min_conf",
            )
        )
        st.session_state.live_max_orders_per_day = int(
            st.slider(
                "Max auto-live orders / day",
                1,
                15,
                int(st.session_state.get("live_max_orders_per_day", 6)),
                key="live_daily_cap",
            )
        )
        st.session_state.live_cooldown_minutes = int(
            st.slider(
                "Cooldown per symbol (minutes)",
                15,
                180,
                int(st.session_state.get("live_cooldown_minutes", 45)),
                key="live_cd_min",
            )
        )
        st.session_state.live_max_position_pct_bp = float(
            st.slider(
                "Max % of buying power per auto-buy",
                4,
                22,
                int(float(st.session_state.get("live_max_position_pct_bp", 0.12)) * 100),
                key="live_max_bp_pct",
            )
        ) / 100.0
        st.caption(
            "Orders use ATR%, confidence curve, and VIX spike detection — not financial advice. "
            "Paper test first."
        )

    st.markdown("#### Manual live order")
    test_symbol = st.text_input("Symbol", value="AAPL", key="manual_test_symbol")
    test_symbol = (test_symbol or "AAPL").upper().strip()
    test_qty = st.number_input("Qty", min_value=1, value=1, step=1, key="manual_test_qty")
    side_choices = ["buy"] if _broker_manual_sell_disabled() else ["buy", "sell"]
    if _broker_manual_sell_disabled():
        st.caption("Manual **sell** is off (`BROKER_DISABLE_MANUAL_SELL`) — reduces risk if someone misuses the session.")
    test_side = st.selectbox("Side", side_choices, key="manual_order_side")

    order_totp = ""
    if _broker_order_totp_required():
        if current_user() and is_auth_required():
            order_totp = st.text_input(
                "Authenticator code to confirm this order (6 digits)",
                max_chars=8,
                key="manual_order_totp",
                help="Set env BROKER_ORDER_TOTP=1 to require this for every manual order.",
            )
        else:
            st.warning("Set up app login (auth_users.json) to use BROKER_ORDER_TOTP confirmation.")

    manual_col1, manual_col2 = st.columns(2)
    with manual_col1:
        if st.button("Send order", key="send_test_order"):
            if _broker_order_totp_required() and is_auth_required() and current_user():
                rec = load_user_record(current_user() or "")
                sec = str(rec.get("totp_secret_base32", "") if rec else "").strip()
                if not sec or not verify_totp(sec, order_totp):
                    st.error("Enter a valid 6-digit authenticator code to confirm this order.")
                else:
                    ok, msg = send_order(test_symbol, int(test_qty), test_side)
                    if ok:
                        st.success(msg)
                    else:
                        st.error(msg)
            elif _broker_order_totp_required() and not current_user():
                st.error("Log in to the app to confirm orders with your authenticator.")
            else:
                ok, msg = send_order(test_symbol, int(test_qty), test_side)
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)

    with manual_col2:
        if st.button("Disconnect", key="disconnect_broker"):
            st.session_state.broker_connected = False
            st.session_state.broker_api = None
            st.session_state.broker_cash = 0.0
            st.session_state.broker_buying_power = 0.0
            st.session_state.live_trading_active = False
            st.warning("Disconnected.")


def inject_theme_css(dark: bool) -> None:
    if dark:
        st.markdown(
            """
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,600;0,9..40,700;1,9..40,400&display=swap');
    html, body, [class*="css"]  { font-family: 'DM Sans', ui-sans-serif, system-ui, sans-serif; }
    .stApp { background: #131722; color: #d1d4dc; }
    h1 { color: #f0f3f6; font-weight: 700; font-size: 2.35rem; letter-spacing: -0.02em; }
    h2 { color: #787b86; font-weight: 600; font-size: 1.2rem; border-bottom: 1px solid #2a2e39; padding-bottom: 10px; margin-top: 24px; text-transform: uppercase; letter-spacing: 0.04em; }
    h3 { color: #d1d4dc; font-weight: 600; }
    h4 { color: #787b86; font-size: 0.95rem; font-weight: 600; margin-top: 1rem; }
    [data-testid="stSidebar"] { background: #1e222d; border-right: 1px solid #2a2e39; }
    [data-baseweb="tab-list"] { background: #1e222d; border-radius: 8px; padding: 6px; gap: 4px; border: 1px solid #2a2e39; }
    button[kind="secondary"] { background: #2a2e39; color: #d1d4dc; }
    [data-testid="stAlert"] { background: #1e222d; color: #d1d4dc; border: 1px solid #2a2e39; }
    .tv-quote-strip {
      background: #1e222d; border: 1px solid #2a2e39; border-radius: 8px; padding: 14px 18px; margin: 12px 0 16px 0;
    }
    .tv-q-head { display: flex; flex-wrap: wrap; align-items: baseline; gap: 10px 16px; margin-bottom: 10px; }
    .tv-sym { font-size: 1.5rem; font-weight: 700; color: #d1d4dc; letter-spacing: 0.02em; }
    .tv-name { color: #787b86; font-size: 0.95rem; max-width: 48ch; }
    .tv-exchange { font-size: 0.75rem; color: #5d606b; margin-left: auto; }
    .tv-q-main { display: flex; flex-wrap: wrap; gap: 16px 24px; align-items: flex-start; }
    .tv-last-block { display: flex; flex-direction: column; gap: 4px; min-width: 140px; }
    .tv-last { font-size: 1.85rem; font-weight: 700; color: #d1d4dc; font-variant-numeric: tabular-nums; }
    .tv-chg { font-size: 1rem; font-weight: 600; font-variant-numeric: tabular-nums; }
    .tv-ohlc-grid { display: grid; grid-template-columns: repeat(5, minmax(72px, 1fr)); gap: 8px 16px; flex: 1; min-width: 280px; }
    .tv-cell { display: flex; flex-direction: column; gap: 2px; }
    .tv-lbl { font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.06em; color: #787b86; }
    .tv-num { font-size: 0.95rem; font-weight: 600; color: #d1d4dc; font-variant-numeric: tabular-nums; }
    .tv-q-meta { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; width: 100%; margin-top: 8px; padding-top: 10px; border-top: 1px solid #2a2e39; }
    .tv-meta-pill { font-size: 0.8rem; color: #787b86; background: #131722; padding: 4px 10px; border-radius: 4px; border: 1px solid #2a2e39; }
    .tv-meta-pill .tv-num { font-size: 0.8rem; color: #d1d4dc; }
    .tv-muted { color: #5d606b; }
    .tv-vital-strip {
      display: flex; flex-wrap: wrap; gap: 8px 12px; margin: 10px 0 14px 0; padding: 12px 14px;
      background: #131722; border: 1px solid #2a2e39; border-radius: 8px;
    }
    .tv-vital-chip { font-size: 0.82rem; color: #d1d4dc; border-right: 1px solid #2a2e39; padding-right: 12px; }
    .tv-vital-chip:last-child { border-right: none; }
    .sod-pick-card {
      background: linear-gradient(135deg, #1e293b 0%, #1e222d 100%); border: 1px solid #2962ff55;
      border-radius: 10px; padding: 16px 18px; margin-bottom: 12px;
    }
    .sod-pick-title { font-size: 1.15rem; color: #d1d4dc; }
    .sod-sym { color: #5b8cff; font-weight: 700; font-size: 1.25rem; }
    .sod-sub { font-size: 0.85rem; color: #787b86; margin-top: 6px; }
    .news-breaking-banner {
      background: linear-gradient(90deg, #7f1d1d 0%, #1e222d 55%); border: 1px solid #f2364588;
      border-radius: 8px; padding: 12px 16px; margin-bottom: 14px; display: flex; flex-wrap: wrap;
      gap: 8px 14px; align-items: center; color: #d1d4dc;
    }
    .news-breaking-label {
      background: #f23645; color: white; font-size: 0.7rem; font-weight: 700; text-transform: uppercase;
      letter-spacing: 0.06em; padding: 4px 10px; border-radius: 4px;
    }
    .news-breaking-src { color: #787b86; font-size: 0.85rem; }
    .news-breaking-banner a { color: #5b8cff; font-weight: 600; }
    .news-card-hot { border-left: 3px solid #f23645; }
    [data-testid="stPlotlyChart"] {
      background: #131722; border-radius: 8px; border: 1px solid #2a2e39; overflow: hidden;
      margin-bottom: 8px;
    }
    [data-testid="stPlotlyChart"] iframe { touch-action: none; }
    .metric-box { background: #1e222d; border-radius: 10px; padding: 14px;
      border: 1px solid #2a2e39; text-align: center; margin-bottom: 12px; }
    .metric-label { color: #787b86; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em; }
    .metric-value { color: #d1d4dc; font-size: 1.15rem; font-weight: 700; }
    .buy-verdict { background: linear-gradient(135deg, #1e5c4a 0%, #089981 100%); color: white; padding: 22px; border-radius: 12px;
      font-size: 2rem; font-weight: 700; text-align: center; }
    .dont-verdict { background: linear-gradient(135deg, #8b2d2d 0%, #f23645 100%); color: white; padding: 22px; border-radius: 12px;
      font-size: 2rem; font-weight: 700; text-align: center; }
    .hold-verdict { background: linear-gradient(135deg, #8a6220 0%, #d97706 100%); color: white; padding: 22px; border-radius: 12px;
      font-size: 2rem; font-weight: 700; text-align: center; }
    .holding-card { background: #1e222d; border-radius: 12px; padding: 16px; margin: 12px 0; border-left: 4px solid #2962ff;
      border: 1px solid #2a2e39; }
    .news-card { background: #1e222d; border-radius: 10px; padding: 14px; margin: 10px 0; border: 1px solid #2a2e39; }
    div[data-testid="stSidebarNav"] { display: none; }
</style>
""",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,600;0,9..40,700&display=swap');
    html, body, [class*="css"]  { font-family: 'DM Sans', ui-sans-serif, system-ui, sans-serif; }
    .stApp { background: linear-gradient(180deg, #f0f4fa 0%, #f7fafc 40%, #edf2f7 100%); }
    h1 { color: #1a365d; font-weight: 700; font-size: 2.35rem; letter-spacing: -0.02em; }
    h2 { color: #2c5282; font-weight: 600; font-size: 1.35rem; border-bottom: 2px solid #3182ce; padding-bottom: 10px; margin-top: 28px; }
    [data-baseweb="tab-list"] { background: #fff; border-radius: 12px; padding: 6px; box-shadow: 0 2px 12px rgba(49, 130, 206, 0.12); border: 1px solid #e2e8f0; }
    .metric-box { background: #fff; border-radius: 14px; padding: 14px; box-shadow: 0 2px 12px rgba(0,0,0,0.06); border: 1px solid #e2e8f0; text-align: center; margin-bottom: 12px; }
    .metric-label { color: #718096; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.05em; }
    .metric-value { color: #1a365d; font-size: 1.25rem; font-weight: 700; }
    .buy-verdict { background: linear-gradient(135deg, #2f855a 0%, #38a169 100%); color: white; padding: 22px; border-radius: 16px;
      font-size: 2rem; font-weight: 700; text-align: center; box-shadow: 0 8px 28px rgba(56, 161, 105, 0.25); }
    .dont-verdict { background: linear-gradient(135deg, #c53030 0%, #e53e3e 100%); color: white; padding: 22px; border-radius: 16px;
      font-size: 2rem; font-weight: 700; text-align: center; }
    .hold-verdict { background: linear-gradient(135deg, #c05621 0%, #ed8936 100%); color: white; padding: 22px; border-radius: 16px;
      font-size: 2rem; font-weight: 700; text-align: center; }
    .holding-card { background: #fff; border-radius: 14px; padding: 16px; margin: 12px 0; border-left: 4px solid #3182ce;
      box-shadow: 0 2px 12px rgba(0,0,0,0.06); border: 1px solid #e2e8f0; }
    .news-card { background: #fff; border-radius: 14px; padding: 16px; margin: 10px 0; border: 1px solid #e2e8f0; }
    div[data-testid="stSidebarNav"] { display: none; }
</style>
""",
            unsafe_allow_html=True,
        )


def main() -> None:
    st.set_page_config(
        page_title="AI Stock Investor",
        page_icon="\U0001f4c8",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    init_session_state()

    if is_auth_required():
        if not auth_dependencies_ok():
            st.error("**bcrypt** and **pyotp** are required for login. Run: `pip install bcrypt pyotp`")
            st.stop()
        cm = get_auth_cookie_manager()
        restore_session_from_cookie(cm)
        # CookieManager often hydrates one frame late; one rerun helps restore before showing login.
        if (
            not current_user()
            and cm is not None
            and signing_secret_configured()
            and persistent_cookie_supported()
            and not st.session_state.get("_auth_cookie_hydrate_done")
        ):
            st.session_state["_auth_cookie_hydrate_done"] = True
            st.rerun()
        if not current_user():
            render_login_screen(cm)
            st.stop()

    inject_theme_css(bool(st.session_state.get("theme_dark", True)))
    render_sidebar()

    st.markdown("<h1>\U0001f4c8 AI Stock Investor</h1>", unsafe_allow_html=True)
    _bc = get_brain_config()
    st.caption(
        f"**{_bc.get('engine_label') or BRAIN_ENGINE_ID}** — scoring and risk profiles can be adjusted in **Settings** "
        "or a hosted profile. Outputs are **research-grade heuristics**, not investment advice."
    )

    tab_r, tab_p, tab_l = st.tabs(["Research", "Paper portfolio", "Live broker"])
    with tab_r:
        render_stock_research()
    with tab_p:
        render_paper_account()
    with tab_l:
        render_broker_section()

    st.markdown("---")
    st.markdown(
        '<div style="text-align:center; color:#718096;"><small>Paper mode + optional Alpaca. Real money has risk.</small></div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
