"""
Walk-forward enrichment: Sharpe-like ratio, profit factor, max drawdown on equity curve of trades.
"""
from __future__ import annotations

import math
from typing import Any


def enrich_trade_returns(returns_pct: list[float]) -> dict[str, Any]:
    if not returns_pct:
        return {}
    r = [float(x) for x in returns_pct]
    n = len(r)
    mean = sum(r) / n
    var = sum((x - mean) ** 2 for x in r) / max(1, n - 1)
    std = math.sqrt(var) if var > 0 else 0.0
    # Rough annualized Sharpe assuming ~252/5 trades per year for 5-bar horizon — heuristic label only
    sharpe_like = (mean / std) * math.sqrt(max(1, 252 / max(5, n))) if std > 1e-12 else 0.0

    wins = [x for x in r if x > 0]
    losses = [x for x in r if x <= 0]
    gp = sum(wins) if wins else 0.0
    gl = abs(sum(losses)) if losses else 1e-12
    profit_factor = gp / gl if gl > 0 else float("inf")

    equity = 1.0
    peak = 1.0
    max_dd = 0.0
    for x in r:
        equity *= 1.0 + x / 100.0
        peak = max(peak, equity)
        dd = (peak - equity) / peak * 100.0 if peak > 0 else 0.0
        max_dd = max(max_dd, dd)

    # Consecutive loss / win streaks (trade sequence)
    max_loss_streak = max_win_streak = cur_l = cur_w = 0
    for x in r:
        if x <= 0:
            cur_l += 1
            cur_w = 0
            max_loss_streak = max(max_loss_streak, cur_l)
        else:
            cur_w += 1
            cur_l = 0
            max_win_streak = max(max_win_streak, cur_w)

    neg = [x for x in r if x < 0]
    if len(neg) > 1:
        nm = sum(neg) / len(neg)
        dvar = sum((x - nm) ** 2 for x in neg) / (len(neg) - 1)
        dstd = math.sqrt(dvar) if dvar > 0 else 0.0
    else:
        dstd = std
    sortino_like = (mean / dstd) * math.sqrt(max(1, 252 / max(5, n))) if dstd > 1e-12 else 0.0

    # Ulcer Index (Martin): RMS of drawdown % from running equity peaks (trade path)
    eq_u = 1.0
    peak_u = 1.0
    sq_dd: list[float] = []
    for x in r:
        eq_u *= 1.0 + x / 100.0
        peak_u = max(peak_u, eq_u)
        ddp = (peak_u - eq_u) / peak_u * 100.0 if peak_u > 0 else 0.0
        sq_dd.append(ddp * ddp)
    ulcer_index = math.sqrt(sum(sq_dd) / len(sq_dd)) if sq_dd else 0.0

    # Compound path return vs max DD (recovery / Calmar-style labels)
    eq_end = 1.0
    for x in r:
        eq_end *= 1.0 + x / 100.0
    compound_return_pct = (eq_end - 1.0) * 100.0
    recovery_factor = compound_return_pct / max_dd if max_dd > 1e-9 else 0.0
    calmar_like = (
        (compound_return_pct / max_dd) * math.sqrt(max(1, 252 / max(5, n))) if max_dd > 1e-9 else 0.0
    )

    sr = sorted(r)
    i5 = max(0, min(n - 1, int(0.05 * (n - 1))))
    i95 = max(0, min(n - 1, int(0.95 * (n - 1))))
    p5, p95 = sr[i5], sr[i95]
    tail_ratio = (p95 / abs(p5)) if abs(p5) > 1e-9 else None

    # Sample skewness (trade returns; Fisher-Pearson)
    s_samp = math.sqrt(sum((x - mean) ** 2 for x in r) / max(1, n - 1))
    if n >= 3 and s_samp > 1e-12:
        skewness = (n / ((n - 1) * (n - 2))) * sum(((x - mean) / s_samp) ** 3 for x in r)
    else:
        skewness = 0.0

    pos_sum = sum(x for x in r if x > 0)
    neg_sum = abs(sum(x for x in r if x < 0))
    omega_ratio = (pos_sum / neg_sum) if neg_sum > 1e-12 else (999.0 if pos_sum > 0 else 0.0)

    return {
        "sharpe_like": round(sharpe_like, 3),
        "sortino_like": round(sortino_like, 3),
        "profit_factor": round(profit_factor, 3) if profit_factor != float("inf") else 999.0,
        "max_drawdown_pct": round(max_dd, 2),
        "expectancy_pct": round(mean, 4),
        "max_loss_streak": int(max_loss_streak),
        "max_win_streak": int(max_win_streak),
        "largest_win_pct": round(max(r), 4),
        "largest_loss_pct": round(min(r), 4),
        "ulcer_index": round(ulcer_index, 3),
        "compound_return_pct": round(compound_return_pct, 4),
        "recovery_factor": round(recovery_factor, 3),
        "calmar_like": round(calmar_like, 3),
        "tail_ratio_p95_over_abs_p5": round(tail_ratio, 3) if tail_ratio is not None else None,
        "return_skewness": round(skewness, 4),
        "omega_ratio": round(omega_ratio, 3) if omega_ratio < 999.0 else 999.0,
    }


__all__ = ["enrich_trade_returns"]
