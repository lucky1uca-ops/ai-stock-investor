"""
Professional trading stack hooks: broker market data, optional Polygon/Finnhub, deployment notes.

What cannot be done in open source alone (needs your paid accounts + legal agreements):
- Exchange colocation, DMA membership, proprietary OMS/EMS
- Nasdaq TotalView / full L2 as a retail Yahoo app
- Bloomberg/Reuters terminal data

What this module does: unify env-based APIs so when you add keys, the app lights up.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any

import requests

# -----------------------------------------------------------------------------
# Optional Alpaca (same REST client pattern as app.py)
# -----------------------------------------------------------------------------
try:
    import alpaca_trade_api as tradeapi

    _ALPACA_PKG = True
except ImportError:
    tradeapi = None  # type: ignore[misc, assignment]
    _ALPACA_PKG = False


@dataclass
class ProStackStatus:
    """Lights-up matrix for the UI."""

    alpaca_rest: bool = False
    alpaca_data_feed: str = "not configured"  # e.g. sip, iex
    polygon: bool = False
    finnhub: bool = False
    level2_capable: bool = False
    options_flow_capable: bool = False
    realtime_polling: bool = False
    messages: list[str] = field(default_factory=list)


def _env(name: str, default: str = "") -> str:
    return (os.environ.get(name) or default).strip()


def detect_status() -> ProStackStatus:
    s = ProStackStatus()
    key = _env("ALPACA_API_KEY") or _env("APCA_API_KEY_ID")
    sec = _env("ALPACA_SECRET_KEY") or _env("APCA_API_SECRET_KEY")
    s.alpaca_rest = bool(_ALPACA_PKG and key and sec)
    if s.alpaca_rest:
        s.alpaca_data_feed = _env("ALPACA_DATA_FEED", "sip (if subscribed)") or "sip"
    s.polygon = bool(_env("POLYGON_API_KEY"))
    s.finnhub = bool(_env("FINNHUB_API_KEY"))
    s.level2_capable = bool(_env("ALPACA_SIP_SUBSCRIBED") in ("1", "true", "yes") or s.polygon)
    s.options_flow_capable = bool(_env("UNUSUAL_WHALES_API_KEY") or _env("FINNHUB_API_KEY"))
    s.realtime_polling = _env("PRO_STACK_REALTIME_POLL", "").lower() in ("1", "true", "yes")
    s.messages.extend(
        [
            "Colocation / DMA / bank-grade OMS: not bundled — contract with brokers/exchanges.",
            "TotalView L2: subscribe via broker (IBKR, DAS, etc.) — this app shows status only.",
        ]
    )
    return s


def _alpaca_rest_paper() -> Any | None:
    if not _ALPACA_PKG or tradeapi is None:
        return None
    key = _env("ALPACA_API_KEY") or _env("APCA_API_KEY_ID")
    sec = _env("ALPACA_SECRET_KEY") or _env("APCA_API_SECRET_KEY")
    if not key or not sec:
        return None
    live = _env("ALPACA_LIVE", "").lower() in ("1", "true", "yes")
    base = "https://api.alpaca.markets" if live else "https://paper-api.alpaca.markets"
    try:
        return tradeapi.REST(key, sec, base_url=base, api_version="v2")
    except Exception:
        return None


def fetch_alpaca_latest(symbol: str) -> dict[str, Any] | None:
    """Latest trade + quote from Alpaca data API (needs market data subscription for full SIP)."""
    api = _alpaca_rest_paper()
    if api is None:
        return None
    sym = symbol.upper().strip()
    out: dict[str, Any] = {"symbol": sym, "source": "alpaca"}
    try:
        t = api.get_latest_trade(sym)
        out["last_price"] = float(getattr(t, "price", 0) or 0)
        out["last_size"] = int(getattr(t, "size", 0) or 0)
        out["last_time"] = str(getattr(t, "timestamp", ""))
    except Exception as e:
        out["trade_error"] = str(e)[:200]
    try:
        q = api.get_latest_quote(sym)
        bp = float(getattr(q, "bp", 0) or getattr(q, "bid_price", 0) or 0)
        ap = float(getattr(q, "ap", 0) or getattr(q, "ask_price", 0) or 0)
        out["bid"] = bp
        out["ask"] = ap
        if bp and ap:
            out["spread"] = round(ap - bp, 4)
    except Exception as e:
        out["quote_error"] = str(e)[:200]
    out["fetched_at"] = time.time()
    return out if out.get("last_price") or out.get("bid") else out


def fetch_polygon_last_trade(symbol: str) -> dict[str, Any] | None:
    key = _env("POLYGON_API_KEY")
    if not key:
        return None
    sym = symbol.upper().strip()
    url = f"https://api.polygon.io/v2/last/trade/{sym}"
    try:
        r = requests.get(url, params={"apiKey": key}, timeout=8)
        r.raise_for_status()
        j = r.json()
        st = j.get("results") or j.get("last", {})
        p = st.get("p") or st.get("price")
        if p is None:
            return {"symbol": sym, "source": "polygon", "error": "no price in response", "raw": str(j)[:300]}
        return {
            "symbol": sym,
            "source": "polygon",
            "last_price": float(p),
            "fetched_at": time.time(),
        }
    except Exception as e:
        return {"symbol": sym, "source": "polygon", "error": str(e)[:200]}


def fetch_finnhub_quote(symbol: str) -> dict[str, Any] | None:
    key = _env("FINNHUB_API_KEY")
    if not key:
        return None
    sym = symbol.upper().strip()
    url = "https://finnhub.io/api/v1/quote"
    try:
        r = requests.get(url, params={"symbol": sym, "token": key}, timeout=8)
        r.raise_for_status()
        j = r.json()
        c = j.get("c")
        if c is None:
            return None
        return {
            "symbol": sym,
            "source": "finnhub",
            "last_price": float(c),
            "pc": j.get("pc"),
            "fetched_at": time.time(),
        }
    except Exception:
        return None


def professional_snapshot(symbol: str) -> dict[str, Any]:
    """Aggregate what we can resolve for one ticker (for Research panel)."""
    sym = symbol.upper().strip()
    out: dict[str, Any] = {"symbol": sym, "status": detect_status()}
    a = fetch_alpaca_latest(sym)
    if a:
        out["alpaca"] = a
    p = fetch_polygon_last_trade(sym)
    if p:
        out["polygon"] = p
    f = fetch_finnhub_quote(sym)
    if f:
        out["finnhub"] = f
    out["level2"] = {
        "available": bool(out["status"].level2_capable),
        "note": "Wire your broker’s L2 window (DAS/IBKR/Tradestation). In-app L2 needs vendor API + entitlement.",
    }
    out["options_flow"] = {
        "available": bool(out["status"].options_flow_capable),
        "note": "Unusual Whales / FlowAlgo / Cboe LiveVol — add API keys in .env when subscribed.",
    }
    out["execution"] = {
        "alpaca_orders": bool(out["status"].alpaca_rest),
        "note": "DMA/smart routing: use broker workstation; this app sends simple market orders via Alpaca when connected.",
    }
    return out


DEPLOY_NOTES = """
=== Run like a small production service ===
1. Copy .env.example to .env and fill API keys (never commit .env).
2. docker compose up --build
3. Put Caddy or nginx TLS in front for HTTPS; set AUTH_COOKIE_SECURE=1
4. For 24/7: host on a VPS, use restart: always in compose, log rotation.

=== Keys (optional) ===
- ALPACA_API_KEY + ALPACA_SECRET_KEY — quotes/trades + paper/live orders
- POLYGON_API_KEY — backup real-time last trade
- FINNHUB_API_KEY — quote + can extend to news sentiment
- PRO_STACK_REALTIME_POLL=1 — with st_autorefresh, poll Alpaca in Research (see app)

Institutional gaps: colocation, FIX/DMA, Bloomberg — contract-only.
"""


def format_snapshot_for_ui(snap: dict[str, Any]) -> list[str]:
    """Human lines for Streamlit (no raw JSON dump)."""
    lines: list[str] = []
    st = snap.get("status")
    if isinstance(st, ProStackStatus):
        lines.append(
            f"Config: Alpaca REST={'on' if st.alpaca_rest else 'off'} · "
            f"Polygon={'on' if st.polygon else 'off'} · Finnhub={'on' if st.finnhub else 'off'}"
        )
    if "alpaca" in snap and isinstance(snap["alpaca"], dict):
        a = snap["alpaca"]
        if a.get("last_price"):
            lines.append(
                f"Alpaca last: **{a['last_price']:.4f}** (bid {a.get('bid', '—')} / ask {a.get('ask', '—')})"
            )
        elif a.get("trade_error"):
            lines.append(f"Alpaca trade: {a['trade_error'][:120]}")
    if "polygon" in snap and isinstance(snap["polygon"], dict):
        p = snap["polygon"]
        if p.get("last_price"):
            lines.append(f"Polygon last: **{p['last_price']:.4f}**")
        elif p.get("error"):
            lines.append(f"Polygon: {p['error'][:120]}")
    if "finnhub" in snap and isinstance(snap["finnhub"], dict) and snap["finnhub"].get("last_price"):
        f = snap["finnhub"]
        lines.append(f"Finnhub last: **{f['last_price']:.4f}**")
    l2 = snap.get("level2") or {}
    lines.append(f"L2: {l2.get('note', '')}")
    of = snap.get("options_flow") or {}
    lines.append(f"Options flow APIs: {of.get('note', '')}")
    return lines


__all__ = [
    "ProStackStatus",
    "detect_status",
    "professional_snapshot",
    "fetch_alpaca_latest",
    "fetch_polygon_last_trade",
    "fetch_finnhub_quote",
    "DEPLOY_NOTES",
    "format_snapshot_for_ui",
]
