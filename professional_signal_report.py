"""
Institutional-style presentation layer: setup grade (A+–F), data-quality warnings, checklist.
Does not change the underlying ensemble math — only structures output for pro UX.
"""
from __future__ import annotations

from typing import Any

PRO_DISCLAIMER_SHORT = (
    "Heuristic research signal — not investment advice. "
    "No performance guarantee. You control size, stops, and execution."
)


def _choppy(reasons: list[str]) -> bool:
    return any("Chop regime" in str(r) or "chop" in str(r).lower() for r in reasons)


def build_professional_report(
    verdict: str,
    confidence: int,
    reasons: list[str],
    hist_len: int,
    indicators: dict[str, Any] | None,
    news_headline_count: int,
    *,
    threshold_buy: int = 64,
    threshold_dont: int = 36,
) -> dict[str, Any]:
    ind = indicators or {}
    warnings: list[str] = []
    checklist: list[tuple[str, bool]] = []

    checklist.append(("History depth (50+ daily bars)", hist_len >= 50))
    checklist.append(("Headlines available for catalyst context", news_headline_count > 0))
    vol_r = ind.get("Vol_Ratio")
    try:
        vr = float(vol_r) if vol_r is not None else 1.0
    except (TypeError, ValueError):
        vr = 1.0
    checklist.append(("Volume vs 20d average (not dead)", vr >= 0.65))
    if vr < 0.55:
        warnings.append("Volume is light vs 20d average — liquidity / slippage risk.")
    if hist_len < 50:
        warnings.append("Window has fewer than 50 sessions — long-horizon model parts are thin.")
    if news_headline_count == 0:
        warnings.append("No news headlines in this pass — verify catalyst manually.")
    if _choppy(reasons):
        warnings.append("Choppy regime flagged — trend signals are less reliable.")
    rsi = ind.get("RSI")
    try:
        rsi_f = float(rsi) if rsi is not None else 50.0
    except (TypeError, ValueError):
        rsi_f = 50.0
    if rsi_f > 82:
        warnings.append("RSI stretched — chase / pullback risk.")

    # Grade code + label
    code = "C"
    label = "Neutral / wait for alignment"
    v = verdict.strip().upper()
    cb = confidence

    if "DON'T" in v or cb <= threshold_dont:
        code = "F"
        label = "Avoid — structural / risk-off tilt"
    elif "HOLD" in v or "WAIT" in v:
        if cb >= 52:
            code = "C+"
            label = "No clear edge — stay flat or reduce size"
        else:
            code = "D"
            label = "Weak setup — patience"
    elif "BUY" in v:
        passes = sum(1 for _, ok in checklist if ok)
        if cb >= 78 and passes >= 3 and hist_len >= 60 and not _choppy(reasons):
            code = "A+"
            label = "High-conviction long (multi-factor alignment)"
        elif cb >= 72 and passes >= 2:
            code = "A"
            label = "Solid long bias — confirm on your execution timeframe"
        elif cb >= threshold_buy:
            code = "B"
            label = "Actionable long — size per risk rules"
        else:
            code = "C"
            label = "Buy label but score soft — treat as speculative"
    else:
        code = "C"
        label = "Unclassified — review raw reasons"

    summary = f"**{code}** · {label} · ensemble **{cb}/100**"

    return {
        "grade_code": code,
        "grade_label": label,
        "summary_markdown": summary,
        "warnings": warnings[:6],
        "checklist": checklist,
        "disclaimer": PRO_DISCLAIMER_SHORT,
    }


__all__ = ["build_professional_report", "PRO_DISCLAIMER_SHORT"]
