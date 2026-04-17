"""
Enforceable risk limits for paper (and future live) automation — pro desks separate this from alpha.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class RiskLimits:
    max_positions: int = 8
    max_position_pct_of_cash: float = 28.0  # align with existing paper sizing cap
    max_daily_loss_pct_of_start: float = 5.0  # block new buys if daily P&L worse than this
    min_confidence_buy: int = 64  # overridden by brain_config


def limits_from_brain(cfg: dict[str, Any]) -> RiskLimits:
    return RiskLimits(
        max_positions=int(cfg.get("risk_max_positions", cfg.get("max_paper_positions", 8))),
        max_position_pct_of_cash=float(cfg.get("risk_max_position_pct_cash", 28.0)),
        max_daily_loss_pct_of_start=float(cfg.get("risk_max_daily_loss_pct", 5.0)),
        min_confidence_buy=int(cfg.get("threshold_buy", 64)),
    )


def paper_buy_allowed(
    *,
    cash: float,
    equity_start_today: float,
    daily_pnl: float,
    n_positions: int,
    confidence: int,
    verdict: str,
    limits: RiskLimits,
) -> tuple[bool, str]:
    """Returns (allowed, message). Blocks new risk when limits hit."""
    if verdict != "BUY" or confidence < limits.min_confidence_buy:
        return True, "ok"
    if n_positions >= limits.max_positions:
        return False, f"Max positions ({limits.max_positions}) reached."
    if equity_start_today > 0 and daily_pnl < 0:
        loss_pct = abs(daily_pnl) / equity_start_today * 100.0
        if loss_pct >= limits.max_daily_loss_pct_of_start:
            return (
                False,
                f"Daily loss limit (~{limits.max_daily_loss_pct_of_start}% of day start equity) — no new buys.",
            )
    if cash <= 0:
        return False, "No cash."
    return True, "ok"


__all__ = ["RiskLimits", "limits_from_brain", "paper_buy_allowed"]
