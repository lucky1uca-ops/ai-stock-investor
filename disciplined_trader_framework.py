"""
The "12 things" discipline framework + five professional entry patterns (daily proxies).

Real VWAP hold, opening range, 9 EMA, and sub-minute volume need intraday data — those paths
say so explicitly. This does not guarantee daily profit; execution is on you.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from hype_trader_brain import catalyst_tier_from_news, gap_volume_proxies


def _safe_vol(df: pd.DataFrame) -> pd.Series:
    v = df["Volume"] if "Volume" in df.columns else pd.Series(0.0, index=df.index)
    return pd.to_numeric(v, errors="coerce").fillna(0.0)


def _vwap_proxy_series(df: pd.DataFrame, vol: pd.Series, window: int = 20) -> pd.Series:
    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
    num = (tp * vol).rolling(window).sum()
    den = vol.rolling(window).sum().replace(0, np.nan)
    return num / den


def pattern_a_vwap_hold_reclaim(df: pd.DataFrame) -> tuple[float, list[str]]:
    """Pattern A: VWAP hold/reclaim — 5m VWAP requires intraday; daily VWAP proxy only."""
    reasons: list[str] = []
    if len(df) < 25:
        return 50.0, reasons
    vol = _safe_vol(df)
    vw = _vwap_proxy_series(df, vol, 20)
    if vw.isna().all():
        return 50.0, reasons
    c, l, o = df["Close"], df["Low"], df["Open"]
    v_ma = vol.rolling(10).mean()
    last_vw = float(vw.iloc[-1])
    last_c = float(c.iloc[-1])
    prev_c = float(c.iloc[-2])
    prev_vw = float(vw.iloc[-2])
    last_low = float(l.iloc[-1])
    vol_confirm = float(vol.iloc[-1]) > float(v_ma.iloc[-1]) * 1.05 if pd.notna(v_ma.iloc[-1]) else False
    reclaim = last_c > last_vw and (prev_c <= prev_vw * 1.002 or last_low <= last_vw * 1.008)
    if reclaim and vol_confirm:
        reasons.append(
            "Pattern A proxy: reclaim/hold vs 20d VWAP proxy + volume — confirm on 5m chart VWAP"
        )
        return 72.0, reasons
    if last_c > last_vw:
        reasons.append("Pattern A: price above VWAP proxy — pullback entry needs live 5m VWAP")
        return 58.0, reasons
    reasons.append("Pattern A: full VWAP bounce rules need intraday (5m) data")
    return 48.0, reasons


def pattern_b_opening_range_breakout(_df: pd.DataFrame) -> tuple[float, list[str]]:
    """Pattern B: ORB — not computable on daily bars."""
    return 50.0, [
        "Pattern B (Opening range breakout): needs first 15m high/low + volume — use your platform; not scored here"
    ]


def pattern_c_gap_and_hold(df: pd.DataFrame, gap: dict[str, float]) -> tuple[float, list[str]]:
    """Pattern C: Gap-and-hold — daily proxy for gap + hold in bar."""
    reasons: list[str] = []
    if not gap:
        return 50.0, reasons
    g = gap.get("gap_pct", 0)
    o, h, l, c = df["Open"].iloc[-1], df["High"].iloc[-1], df["Low"].iloc[-1], df["Close"].iloc[-1]
    rng = h - l
    pos = (c - l) / rng if rng > 1e-9 else 0.5
    if g > 5 and c > o and pos >= 0.45:
        reasons.append("Pattern C proxy: gap >5% + hold upper half of day — confirm pre-market high hold")
        return 70.0, reasons
    if g > 5:
        reasons.append("Pattern C: large gap — check hold above pre-market high on 1–5m")
        return 55.0, reasons
    return 50.0, reasons


def pattern_d_first_pullback(df: pd.DataFrame) -> tuple[float, list[str]]:
    """Pattern D: First pullback after momentum — 1m/9 EMA need intraday; daily approximation."""
    reasons: list[str] = []
    if len(df) < 6:
        return 50.0, reasons
    o, c = df["Open"], df["Close"]
    green = c > o
    try:
        if (
            bool(green.iloc[-1])
            and not bool(green.iloc[-2])
            and bool(green.iloc[-3])
            and bool(green.iloc[-4])
            and bool(green.iloc[-5])
        ):
            reasons.append(
                "Pattern D proxy: momentum then red pullback then green — 9 EMA rule needs intraday"
            )
            return 68.0, reasons
    except Exception:
        pass
    reasons.append("Pattern D: three up days + pullback + resume is easier to see on 1–5m with 9 EMA")
    return 50.0, reasons


def pattern_e_news_reversal(
    df: pd.DataFrame,
    gap: dict[str, float],
    tier: str,
    news_titles: list[str] | None,
) -> tuple[float, list[str]]:
    """Pattern E: News-driven reversal — gap + fade + support bounce (daily heuristic)."""
    reasons: list[str] = []
    if not gap:
        return 50.0, reasons
    g = gap.get("gap_pct", 0)
    o, h, l, c = float(df["Open"].iloc[-1]), float(df["High"].iloc[-1]), float(df["Low"].iloc[-1]), float(df["Close"].iloc[-1])
    rng = h - l
    body = abs(c - o)
    lower_wick = min(o, c) - l
    # Hammer-like after gap context (any headline context helps)
    if news_titles and g > 1.5:
        if rng > 1e-9 and lower_wick > body * 1.1 and c > o:
            reasons.append("Pattern E proxy: news + gap + rejection wick + green close — verify VWAP/premarket low")
            return 66.0, reasons
        if g > 3 and c < o:
            reasons.append("Pattern E: gap + fade bar — watch for support test at VWAP/premarket low")
            return 54.0, reasons
    reasons.append("Pattern E: needs catalyst + intraday fade/bounce — headline tier helps")
    return 50.0, reasons


def risk_math_and_sizing_lines(
    account_usd: float | None,
    risk_pct_per_trade: float = 0.5,
    daily_target_usd: float | None = None,
    daily_loss_limit_pct: float = 3.0,
) -> list[str]:
    """Section 4–5: risk math (illustrative)."""
    lines: list[str] = []
    if account_usd and account_usd > 0:
        rpt = account_usd * (risk_pct_per_trade / 100.0)
        lines.append(
            f"Risk math: {risk_pct_per_trade:.1f}% of ${account_usd:,.0f} ≈ ${rpt:,.0f} risk/trade (example sizing input)."
        )
        lines.append(
            f"Position size formula: (risk $) / (stop distance in $) — e.g. ${rpt:,.0f} / $0.50 = {int(rpt / 0.5)} shares (illustrative)."
        )
        lines.append(
            f"Daily loss limit example: {daily_loss_limit_pct:.0f}% of account ≈ ${account_usd * daily_loss_limit_pct / 100:,.0f} — stop trading if hit."
        )
        if daily_target_usd:
            lines.append(
                f"At 2:1 reward:risk, ~34% win rate can work mathematically — still not a forecast; pros often track 50–65% with edge."
            )
    else:
        lines.append("Set disciplined_account_usd in brain_config.json for risk-math lines in the brain.")
    return lines


def preparation_discipline_strings() -> list[str]:
    """Sections 1, 3, 6, 7, 8, 9 — short reminders for the reason list."""
    return [
        "Prep (non-negotiable): scan, catalyst, levels, SI/borrow, context, alerts, size, entry rules — or you're gambling.",
        "Exits: hard stop before entry; trail after 2R; partials at 1R/2R/3R; time stop; VWAP breach; daily loss cap.",
        "Routine: prime window often 9:30–11:30 ET; lunch lull — reduce size; journal after close.",
        "Journal: time, pattern (A–E), size, stop, exit, emotion, rule-followed — review weekly.",
        "Sins to avoid: add to losers, widen stops, no stop, revenge/overtrade, low-float chaos, news without skill.",
        "Before trade ask: pattern match? stop placed? size correct? calm? If no → don't trade.",
        "Re-entry test: If I weren't in this trade, would I enter now? If no → exit.",
        "Consistency = repetition of habits — not more indicators.",
    ]


def five_patterns_composite_score(
    df: pd.DataFrame,
    indicators: dict[str, Any] | None,
    news_titles: list[str] | None,
) -> tuple[float, dict[str, float], list[str]]:
    """Average 0–100 of pattern A–E scores (B fixed at 50 = intraday-only)."""
    gap, _gr = gap_volume_proxies(df)
    tier, _ = catalyst_tier_from_news(news_titles)
    sa, ra = pattern_a_vwap_hold_reclaim(df)
    sb, rb = pattern_b_opening_range_breakout(df)
    sc, rc = pattern_c_gap_and_hold(df, gap)
    sd, rd = pattern_d_first_pullback(df)
    se, re = pattern_e_news_reversal(df, gap, tier, news_titles)
    scores = {"A_vwap": sa, "B_orb": sb, "C_gap_hold": sc, "D_pullback": sd, "E_news_rev": se}
    avg = float(np.mean(list(scores.values())))
    reasons = ra + rb + rc + rd + re
    return avg, scores, reasons


def disciplined_trader_layer_score(
    symbol: str,
    hist: pd.DataFrame,
    indicators: dict[str, Any] | None,
    news_titles: list[str] | None,
    *,
    account_usd: float | None = None,
    risk_pct_per_trade: float = 0.5,
    daily_target_usd: float | None = None,
) -> tuple[float, list[str], dict[str, Any]]:
    """
    0–100 discipline layer: five pattern proxies + risk education. Not a profit guarantee.
    """
    _ = symbol
    if hist.empty or len(hist) < 50:
        return 50.0, ["Discipline layer: insufficient history"], {}

    avg, scores, pr = five_patterns_composite_score(hist, indicators, news_titles)
    reasons: list[str] = list(pr[:12])
    reasons.extend(risk_math_and_sizing_lines(account_usd, risk_pct_per_trade, daily_target_usd))
    reasons.extend(preparation_discipline_strings()[:5])

    score = float(max(0.0, min(100.0, avg)))
    meta = {
        "pattern_scores": scores,
        "note": "Five patterns mastered on simulator; brain uses daily proxies only.",
    }
    return score, reasons[:28], meta


# Reference copy for UI (Streamlit markdown). Educational only.
TWELVE_PILLARS_MARKDOWN = """
### The 12 things that support disciplined execution

**1. Pre-market preparation (non-negotiable)**  
Scan gappers, know the catalyst, mark levels (pre-market H/L, VWAP, prior day H/L), check SI/borrow, market context (SPY, VIX, calendar), alerts on a small watchlist, position size from loss limit, clear entry rules. Without this → gambling.

**2. Five entry patterns (master these)**  
- **A — VWAP hold/reclaim** (5m): above VWAP, pullback, bounce with volume; entry on reclaim.  
- **B — Opening range breakout** (15m OR): break OR high with volume; stop under OR low.  
- **C — Gap-and-hold**: gap up meaningfully, hold above pre-market high into the open.  
- **D — First pullback after momentum**: impulse, first red, hold above 9 EMA, enter on next green.  
- **E — News-driven reversal**: gap on news, fade, support at VWAP or pre-market low, bounce with volume.

**3. Exit rules**  
Hard stop (set before entry), trail after 2R, partials at 1R/2R/3R, time stop (15–30m), VWAP breach for momentum longs, daily loss limit (e.g. 3–5%), optional daily win cap.

**4. Risk math**  
Example: $50k account, $250 risk/trade (0.5%), max 4–6 trades, ~3% daily max loss, aim ≥2:1 R:R. At 2:1, ~34% win rate can work on paper; many pros still track higher win rates with edge.

**5. Position size**  
`Shares = (risk $) / (stop distance $)` — never wing this mid-trade.

**6. Daily routine**  
Pre-market scan → mark levels → calendar → prime window (often 9:30–11:30 ET) → lunch lull caution → journal after close.

**7. Journal**  
Time in/out, symbol, pattern (A–E), size, stop, exit reason, screenshot, emotion, rules followed — weekly review.

**8. Deadly sins**  
Adding to losers, moving stops wider, no stop, revenge/overtrading, low-float chaos without skill, major news without experience.

**9. Psychology**  
Pre-trade checklist; after loss — accept and review; after win — don’t size up impulsively.

**10. Technology**  
Real-time data, fast broker, scanner, backups — match your style.

**11. Learning path**  
Paper/small size first; scale only after process is boring and repeatable.

**12. The one question**  
*If I weren’t already in this, would I enter right now?* If no → exit.

---

**Condensed truth:** profitability comes from **repetition of the right habits**, not from stacking indicators. This app’s brain scores **daily proxies** for patterns A–E; **intraday execution** is on your platform.

*Educational only — not financial advice.*
"""


__all__ = [
    "disciplined_trader_layer_score",
    "five_patterns_composite_score",
    "TWELVE_PILLARS_MARKDOWN",
    "risk_math_and_sizing_lines",
]
