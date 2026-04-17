"""
Hype / day-trading style checklist: reality-check math, confluence (3–5 pillars), and daily-OHLCV
proxies for gap/RVOL, catalyst tiers (from news text), squeeze metrics, intermarket context,
meme-pattern tags, and risk-education strings.

This does NOT guarantee daily profits, does not "learn" from your P&L (no online ML here), and
cannot access pre-market L2, Reddit counts, or options flow without additional data feeds.
Tune outcomes via brain_config.json + your own trade journal — not financial advice.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf


def _safe_vol(df: pd.DataFrame) -> pd.Series:
    v = df["Volume"] if "Volume" in df.columns else pd.Series(0.0, index=df.index)
    return pd.to_numeric(v, errors="coerce").fillna(0.0)


def _yf_closes(symbols: list[str], period: str = "12d") -> dict[str, pd.Series]:
    out: dict[str, pd.Series] = {}
    try:
        raw = yf.download(
            list(symbols),
            period=period,
            interval="1d",
            progress=False,
            threads=True,
            auto_adjust=True,
        )
    except Exception:
        return out
    if raw.empty:
        return out
    if isinstance(raw.columns, pd.MultiIndex):
        for sym in symbols:
            if ("Close", sym) in raw.columns:
                out[sym] = raw[("Close", sym)].dropna()
    elif "Close" in raw.columns and len(symbols) == 1:
        out[symbols[0]] = raw["Close"].dropna()
    return out


def reality_check_lines(account_usd: float | None, target_daily_usd: float | None) -> list[str]:
    """Part 1 math: required daily % to hit a dollar goal — educational, not a forecast."""
    lines: list[str] = []
    if account_usd and account_usd > 0 and target_daily_usd and target_daily_usd > 0:
        req = 100.0 * target_daily_usd / account_usd
        lines.append(
            f"Reality check: ${target_daily_usd:,.0f}/day on ${account_usd:,.0f} account ≈ {req:.2f}% required daily (before tax & fees) — very hard to sustain."
        )
        if req >= 1.0:
            lines.append("Difficulty: at ≥1%/day on six figures, many pros still have losing months.")
        elif req >= 0.5:
            lines.append("Difficulty: ~0.5%/day on a larger account is still challenging — risk rules matter more than signals.")
        lines.append("Commission drag: if targeting high daily $, keep fees a small fraction of gross or edge disappears.")
    else:
        lines.append(
            "Reality check: set `hype_reality_account_usd` and `hype_reality_target_usd` in brain_config.json to see required daily %."
        )
    lines.append(
        "Pro framework: seek confluence among 3–5 factors (not 500 separate checks) — this layer scores a few pillars only."
    )
    return lines


def _news_blob(titles: list[str] | None) -> str:
    if not titles:
        return ""
    return " ".join(titles).lower()


def catalyst_tier_from_news(titles: list[str] | None) -> tuple[str, list[str]]:
    """
    Categories 2 & 14 (partial): keyword tiers for headlines — coarse, not NLP-perfect.
    Returns tier label + reasons.
    """
    reasons: list[str] = []
    blob = _news_blob(titles)
    if not blob.strip():
        return "unknown", ["No catalyst text (add headlines or enable news fetch)"]

    high_kw = (
        "fda approval",
        "fda approves",
        "breakthrough therapy",
        "phase 3",
        "phase 3 trial",
        "acquisition",
        "to acquire",
        "merger",
        "partnership",
        "strategic partnership",
        "nvidia",
        "microsoft",
        "amazon",
        "patent",
        "licensing agreement",
        "government contract",
    )
    med_kw = (
        "analyst upgrade",
        "price target",
        "revenue beat",
        "earnings beat",
        "buyback",
        "dividend",
        "ceo",
        "product launch",
        "expansion",
    )
    low_kw = (
        "stock offering",
        "secondary offering",
        "registered direct",
        "atm offering",
        "dilution",
        "reverse split",
        "reverse stock split",
        "non-binding",
        "mou",
        "letter of intent",
        "wallstreetbets",
        "wsb",
        "meme",
        "short squeeze",
        "celebrity",
        "unknown reason",
        "no news",
    )

    score_h = sum(1 for k in high_kw if k in blob)
    score_m = sum(1 for k in med_kw if k in blob)
    score_l = sum(1 for k in low_kw if k in blob)

    if score_h >= 1 and score_l == 0:
        reasons.append("Catalyst tier (headline keywords): higher-quality cluster (FDA/M&A/partner/patent-style)")
        return "high", reasons
    if score_l >= 1:
        reasons.append("Catalyst tier: dilution/offering/meme/low-credibility keywords — treat as fragile / short-term")
        return "danger", reasons
    if score_m >= 1:
        reasons.append("Catalyst tier: medium-quality cluster (upgrade/beat/buyback-style)")
        return "medium", reasons
    reasons.append("Catalyst tier: no strong keyword match — verify story manually")
    return "unknown", reasons


def gap_volume_proxies(df: pd.DataFrame) -> tuple[dict[str, float], list[str]]:
    """Category 1 & 6 proxies on daily bars (no true pre-market)."""
    reasons: list[str] = []
    if len(df) < 12:
        return {}, ["Insufficient history for gap/RVOL proxies"]
    o, h, l, c, pc = df["Open"], df["High"], df["Low"], df["Close"], df["Close"].shift(1)
    vol = _safe_vol(df)
    gap_pct = float((o.iloc[-1] - pc.iloc[-1]) / max(abs(pc.iloc[-1]), 1e-9) * 100.0) if pd.notna(pc.iloc[-1]) else 0.0
    v10 = vol.tail(10).mean()
    v30 = vol.tail(30).mean() if len(vol) >= 30 else v10
    vr10 = float(vol.iloc[-1] / v10) if pd.notna(v10) and float(v10) > 0 else 1.0
    vr30 = float(vol.iloc[-1] / v30) if pd.notna(v30) and float(v30) > 0 else 1.0
    if abs(gap_pct) >= 10:
        reasons.append(f"Gap proxy (prev close→open): {gap_pct:+.1f}% — attention name territory")
    if abs(gap_pct) >= 30:
        reasons.append("Gap proxy: very large — halts/liquidity risk; real day traders use pre-market tape")
    if vr10 >= 5:
        reasons.append(f"RVOL proxy vs 10d avg: {vr10:.1f}× — unusual participation")
    if vr10 >= 3:
        reasons.append(f"RVOL proxy vs 10d avg: {vr10:.1f}× (common hype threshold)")
    if vr30 >= 5:
        reasons.append(f"Volume vs 30d avg: {vr30:.1f}×")
    # Gap fade vs gap-and-go (daily proxy)
    last_o, last_c, last_h, last_l = float(o.iloc[-1]), float(c.iloc[-1]), float(h.iloc[-1]), float(l.iloc[-1])
    if gap_pct > 1.5 and last_c < last_o:
        reasons.append("Pattern tag: fade-the-gap proxy (gapped up but closed below open — daily bar)")
    if gap_pct > 1.0 and last_c >= last_o and (last_h - max(last_o, last_c)) < (last_h - last_l) * 0.25:
        reasons.append("Pattern tag: gap-and-go proxy (holds bid side of bar — heuristic)")
    return {"gap_pct": gap_pct, "rvol_10": vr10, "rvol_30": vr30}, reasons


def round_number_distance(price: float) -> tuple[float | None, list[str]]:
    """Category 5: distance to common strikes."""
    reasons: list[str] = []
    if price <= 0:
        return None, reasons
    strikes = [1, 2, 5, 10, 20, 50, 100, 200, 500]
    nearest = min(strikes, key=lambda x: abs(price - x))
    dist = abs(price - nearest) / price * 100.0
    if dist < 0.75:
        reasons.append(f"Near round number ${nearest} — magnet / pin risk")
    return dist, reasons


def short_squeeze_metrics(symbol: str) -> tuple[dict[str, Any], list[str]]:
    """Category 4 partial: Yahoo info only."""
    reasons: list[str] = []
    out: dict[str, Any] = {}
    try:
        info = yf.Ticker(symbol.upper().strip()).info or {}
    except Exception:
        return out, ["Short metrics: fetch failed"]
    if not isinstance(info, dict):
        return out, reasons
    sp = info.get("shortPercentOfFloat") or info.get("short_ratio")
    if sp is not None:
        try:
            pf = float(sp)
            if pf <= 1.0:
                pf *= 100.0
            out["short_pct_float"] = pf
            if pf > 20:
                reasons.append(f"Short % of float (Yahoo) ≈ {pf:.1f}% — squeeze candidate zone")
            elif pf > 10:
                reasons.append(f"Short % of float ≈ {pf:.1f}% — elevated")
        except (TypeError, ValueError):
            pass
    dtc = info.get("shortRatio") or info.get("daysToCover")
    if dtc is not None:
        try:
            out["days_to_cover_proxy"] = float(dtc)
            if float(dtc) > 5:
                reasons.append(f"Days to cover (proxy): {float(dtc):.1f} — higher squeeze potential if catalyst hits")
        except (TypeError, ValueError):
            pass
    sh = info.get("sharesShort")
    if sh:
        out["shares_short"] = int(sh)
    return out, reasons


def intermarket_context() -> tuple[dict[str, float], list[str]]:
    """Category 7 partial: SPY/QQQ/IWM recent direction."""
    reasons: list[str] = []
    syms = ["SPY", "QQQ", "IWM", "BTC-USD"]
    closes = _yf_closes(syms, period="15d")
    out: dict[str, float] = {}
    for sym in syms:
        s = closes.get(sym)
        if s is not None and len(s) >= 6:
            r5 = float(s.iloc[-1] / s.iloc[-6] - 1.0) * 100.0
            out[sym] = r5
    if "SPY" in out:
        reasons.append(f"SPY ~5d return: {out['SPY']:+.2f}% (market tide)")
    if "QQQ" in out and "IWM" in out:
        reasons.append(
            f"QQQ vs IWM 5d: {out['QQQ']:+.2f}% vs {out['IWM']:+.2f}% (tech vs small-cap — meme context)"
        )
    if not out:
        reasons.append("Intermarket: data thin — layer neutral")
    return out, reasons


def fundamentals_risk_notes(symbol: str) -> list[str]:
    """Category 8 partial — filings/auditor need SEC API."""
    notes: list[str] = []
    try:
        info = yf.Ticker(symbol.upper().strip()).info or {}
    except Exception:
        return ["Fundamentals risk: could not load Yahoo profile"]
    if not isinstance(info, dict):
        return notes
    mc = info.get("marketCap")
    if isinstance(mc, (int, float)) and mc < 100_000_000:
        notes.append("Market cap under ~$100M — speculative liquidity (Category 8)")
    fl = info.get("floatShares") or info.get("sharesOutstanding")
    if isinstance(fl, (int, float)) and fl < 10_000_000:
        notes.append("Float under ~10M shares — very volatile (low-float runner risk)")
    et = info.get("earningsTimestamp") or info.get("earningsTimestampStart")
    if et:
        notes.append("Upcoming earnings date in Yahoo profile — binary event if day trading into it")
    notes.append("Offering/S-3/ATM/warrants: check SEC filings — not auto-parsed here")
    return notes


def meme_pattern_tags(
    df: pd.DataFrame,
    tier: str,
    squeeze: dict[str, Any],
    gap: dict[str, float],
) -> list[str]:
    """Category 13 — pattern names when heuristics align (labels only)."""
    tags: list[str] = []
    if not gap:
        return tags
    if gap.get("rvol_10", 0) >= 3 and abs(gap.get("gap_pct", 0)) > 5:
        tags.append("Premarket-style pump proxy (gap + RVOL — confirm on intraday)")
    if squeeze.get("short_pct_float", 0) > 20 and gap.get("rvol_10", 0) > 2:
        tags.append("Squeeze setup proxy (high short % + volume — not confirmation of squeeze)")
    if tier == "danger":
        tags.append("Offering-kill / hype risk — keywords suggest dilution or coordination")
    if tier == "high":
        tags.append("NVIDIA-partner-style narrative possible — verify headline source")
    return tags


def risk_exit_education_strings() -> list[str]:
    """Categories 9 & 14 — process rules (non-predictive)."""
    return [
        "Exit discipline: VWAP/9EMA/OR break rules need intraday series — use your platform.",
        "Max daily loss / time stops are behavioral — brain cannot enforce your account rules.",
        "Avoid: revenge trading, widening stops, adding to losers — log violations in a journal.",
    ]


def confluence_pillars(
    gap: dict[str, float],
    tier: str,
    squeeze: dict[str, Any],
    inter: dict[str, float],
    last_rsi: float | None,
) -> tuple[int, list[str]]:
    """Count 0–5 pillars for Part 3 confluence philosophy."""
    reasons: list[str] = []
    n = 0
    if gap.get("rvol_10", 0) >= 2.5 or abs(gap.get("gap_pct", 0)) > 4:
        n += 1
        reasons.append("Pillar: gap/RVOL proxy active")
    if tier in ("high", "medium"):
        n += 1
        reasons.append("Pillar: catalyst keyword tier supportive")
    if squeeze.get("short_pct_float", 0) > 15:
        n += 1
        reasons.append("Pillar: elevated short interest (Yahoo)")
    if inter.get("SPY", 0) > 0 and inter.get("IWM", 0) > 0:
        n += 1
        reasons.append("Pillar: SPY & IWM both up 5d (risk-on breadth proxy)")
    if last_rsi is not None and 35 < last_rsi < 65:
        n += 1
        reasons.append("Pillar: RSI not pinned at extreme (timing context)")
    reasons.append(f"Confluence count: {n}/5 pillars (target 3–5 aligned for discretionary setups)")
    return n, reasons


def hype_daytrading_layer_score(
    symbol: str,
    hist: pd.DataFrame,
    indicators: dict[str, Any] | None,
    news_titles: list[str] | None,
    *,
    reality_account_usd: float | None = None,
    reality_target_usd: float | None = None,
    include_intermarket: bool = True,
    include_squeeze_fetch: bool = True,
) -> tuple[float, list[str], dict[str, Any]]:
    """
    0–100 score: hype/confluence tilt from proxies + education. Not a profitability model.
    """
    reasons: list[str] = []
    if hist.empty or len(hist) < 50:
        return 50.0, ["Hype layer: insufficient history"], {}

    reasons.extend(reality_check_lines(reality_account_usd, reality_target_usd))

    tier, tr = catalyst_tier_from_news(news_titles)
    reasons.extend(tr)

    gap, gr = gap_volume_proxies(hist)
    reasons.extend(gr[:8])

    squeeze: dict[str, Any] = {}
    if include_squeeze_fetch:
        squeeze, sr = short_squeeze_metrics(symbol)
        reasons.extend(sr[:6])

    inter: dict[str, float] = {}
    if include_intermarket:
        inter, ir = intermarket_context()
        reasons.extend(ir[:5])

    ind = indicators or {}
    rsi_raw = ind.get("RSI")
    try:
        last_rsi = float(rsi_raw) if rsi_raw is not None else None
    except (TypeError, ValueError):
        last_rsi = None

    cp, cr = confluence_pillars(gap, tier, squeeze, inter, last_rsi)
    reasons.extend(cr)

    price = float(hist["Close"].iloc[-1])
    _, rr = round_number_distance(price)
    reasons.extend(rr)

    tags = meme_pattern_tags(hist, tier, squeeze, gap)
    for t in tags[:6]:
        reasons.append(f"Pattern tag: {t}")

    reasons.extend(fundamentals_risk_notes(symbol)[:4])
    reasons.extend(risk_exit_education_strings())

    reasons.append(
        "Social/Twitter/Reddit/Stocktwits/DOM/tape/0DTE options: need APIs — not scored (Categories 3, 6 tape, 11)."
    )
    reasons.append(
        "This layer does not learn from daily PnL; improve via journal + config tuning, not guaranteed edge."
    )

    # Score: start neutral, adjust by tier + gap + confluence + squeeze
    score = 50.0
    if tier == "high":
        score += 10
    elif tier == "medium":
        score += 4
    elif tier == "danger":
        score -= 12
    g = abs(gap.get("gap_pct", 0))
    if g > 8:
        score += min(8.0, (g - 8) * 0.35)
    if gap.get("rvol_10", 0) >= 3:
        score += 6
    if gap.get("rvol_10", 0) >= 5:
        score += 4
    if squeeze.get("short_pct_float", 0) > 20:
        score += 5
    if inter.get("SPY", 0) < -1.5:
        score -= 5
    if cp >= 3:
        score += 8
    if cp >= 4:
        score += 4
    if last_rsi is not None and last_rsi > 85:
        score -= 8
        reasons.append("RSI very high — chase risk on hype names")

    score = float(max(0.0, min(100.0, score)))
    meta = {
        "tier": tier,
        "gap": gap,
        "squeeze": squeeze,
        "intermarket": inter,
        "confluence_pillars": cp,
        "signal_families_note": "Proxies cover small subset of 450+ listed signals; use confluence, not checklist overload.",
    }
    return score, reasons[:36], meta


__all__ = [
    "hype_daytrading_layer_score",
    "reality_check_lines",
    "catalyst_tier_from_news",
]
