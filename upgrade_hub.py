"""
Manifest of “best-of-class” capabilities: what’s implemented, what needs API keys, what cannot be coded.
Used by the UI — not a runtime dependency for core app.
"""
from __future__ import annotations

import os
from typing import Any

MANIFEST_MARKDOWN = """
### Platform capabilities (straightforward view)

| Capability | In this application | Beyond software alone |
|------------|---------------------|-------------------------|
| Multi-factor ensemble scoring + graded report | Yes | — |
| Risk limits (daily loss, position count, size caps) | Yes | Broker enforcement & real margin |
| Signal audit trail | Yes | — |
| Historical simulation, risk ratios, scenario resampling | Yes | Tick-accurate fills & exchange timestamps |
| Intraday context (multi-timeframe bars, gap, volume context, VWAP proxy) | Yes | Level 2 book & time & sales |
| Market sensitivity (beta vs benchmark) | Yes | Full risk model & factor data |
| Optional Polygon / Alpaca / Finnhub integrations | When configured | Vendor accounts & keys |
| Deployment (Docker, HTTPS) | Supported | Hosting & certificates |
| True order-book depth, iceberg, sub-millisecond routing | Not inside this app | Professional data & prime broker access |
| Terminal-grade news & fundamentals | Not inside this app | Third-party terminals & contracts |

**Reality check:** This stack can be pushed very far for research and discipline. **Speed, hidden liquidity, and proprietary data** still come from **vendors, capital, and compliance**—not from more UI polish.

See **What professional day traders pay for** in Research for a practical buying guide.
"""


PRO_DAY_TRADER_SHOPPING_LIST = """
### What professional day traders typically pay for

This app uses **free / cheap retail APIs** where possible. Pros layer **paid market data**, **broker tools**, and **risk capital**. Below is what people buy when they want institutional-grade *edges*—not predictions, but **speed, depth, and information**.

---

#### 1. Market data (the biggest gap vs. this app)

| You want | Why it matters | What people buy (examples) |
|----------|----------------|----------------------------|
| **Level 2 (order book depth)** | See bid/ask stacks, walls, absorption | Exchange **Depth of Book** packages via your broker (e.g. Nasdaq TotalView-style feeds; pricing is broker + exchange pass-through) |
| **Time & Sales (the tape)** | Prints every trade; tape reading | Usually bundled with **pro real-time** from broker or platform |
| **Sub-minute / tick history** | Precise fills, VWAP vs yours | **Polygon**, **IQFeed**, **dxFeed**, exchange direct (expensive); connect vendor keys in your environment |
| **Options: OPRA + NBBO** | Options day trading | **OPRA** subscription through broker; fee per exchange bundle |
| **News faster than headlines** | Catalysts move stocks first | **Benzinga Pro**, **TradeTheNews**, **Briefing.com**; top tier: **Bloomberg Terminal** (institutional contract pricing) |
| **Futures depth** | Index / rates context | **CME** market data via broker or standalone vendor |

*Exchange agreements stay between you and the vendor—software cannot replace that relationship.*

---

#### 2. Execution & broker stack

| You want | What people buy |
|----------|-----------------|
| **Direct market access (DMA)** | Prime / pro equities account; not the same as “app routing” |
| **Smart routing + low latency** | Broker’s **pro / active trader** tier, sometimes colocation (HFT only) |
| **API trading at scale** | **Alpaca**, **Interactive Brokers**, **Tradier**, etc.—compare commissions, margin, short locate |

You already can connect optional keys (**Alpaca**, etc.)—that’s the *minimum* pro execution bridge for automation.

---

#### 3. Platforms & analytics (visual edge)

| Tier | Examples (categories, not endorsements) |
|------|-------------------------------------------|
| **Charts + scans** | TradingView Pro+, TrendSpider, Sierra Chart, NinjaTrader |
| **Order flow / footprint** | Bookmap, Jigsaw (futures-focused tools overlap) |
| **Fundamentals / ownership** | FactSet, CapIQ, Koyfin (lighter); **Bloomberg** at the top |

---

#### 4. Hardware & connectivity (serious home desk)

| Item | Why |
|------|-----|
| **Fiber or low-latency ISP** | Consistent fills during volatility |
| **UPS / battery backup** | Don’t lose access mid-trade |
| **Multiple monitors** | Book + chart + news + risk |
| **Separate trading machine** | Fewer crashes than a cluttered laptop |

*Colocation next to exchanges* is **not** relevant for most discretionary day traders; it’s for automated HFT.

---

#### 5. Capital & structure

| Path | What you “buy” |
|------|----------------|
| **Pattern Day Trader (PDT)** | US: **≥ $25k** equity for unlimited day trades (rule summary—verify with your broker) |
| **Prop firms** | **Evaluation / combine fee** + profit split if funded—not a substitute for skill |
| **Education** | Paid mentorships vary wildly—prefer **auditable** edge (journals, replay tools) over hype |

---

#### 6. What to wire in first (practical order)

1. **Real-time quotes** — broker feed or Polygon-class API; configure credentials in your deployment environment.  
2. **Orders & risk** — Alpaca or your broker’s API for live and paper alignment.  
3. **L2 + tape** — subscribe through your **broker platform** and execute there, or use a vendor that matches your markets.  
4. **News** — add a paid wire if you trade catalysts; free headlines are not a professional edge.

**Disclaimer:** Fees and product names change. Check current **exchange**, **broker**, and **vendor** pricing before buying. Nothing here is financial advice.
"""


def env_status() -> dict[str, Any]:
    return {
        "POLYGON_API_KEY": bool(os.environ.get("POLYGON_API_KEY")),
        "ALPACA_API_KEY": bool(os.environ.get("ALPACA_API_KEY") or os.environ.get("APCA_API_KEY_ID")),
        "FINNHUB_API_KEY": bool(os.environ.get("FINNHUB_API_KEY")),
        "PRO_STACK_REALTIME_POLL": os.environ.get("PRO_STACK_REALTIME_POLL", "0"),
    }


def env_status_display_rows() -> list[tuple[str, str]]:
    """Human-readable integration status for the UI (no env var names shown)."""
    poly = bool(os.environ.get("POLYGON_API_KEY"))
    alp = bool(os.environ.get("ALPACA_API_KEY") or os.environ.get("APCA_API_KEY_ID"))
    fin = bool(os.environ.get("FINNHUB_API_KEY"))
    poll = str(os.environ.get("PRO_STACK_REALTIME_POLL", "0")).strip().lower() in ("1", "true", "yes")
    return [
        ("Polygon market data (optional)", "Connected" if poly else "Not configured"),
        ("Alpaca trading API (optional)", "Connected" if alp else "Not configured"),
        ("Finnhub (optional)", "Connected" if fin else "Not configured"),
        ("Faster quote polling (15s)", "On" if poll else "Off"),
    ]


__all__ = [
    "MANIFEST_MARKDOWN",
    "PRO_DAY_TRADER_SHOPPING_LIST",
    "env_status",
    "env_status_display_rows",
]
