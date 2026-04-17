"""
Elite / max-stack utilities: correlation, Monte Carlo on returns, risk sizing.
Pure Python + yfinance where applicable — no paid APIs required.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ELITE_CEILING_NOTE = (
    "Institutional desks still rely on exchange agreements, direct market access, full order-book "
    "and tape data, and proprietary research feeds. Those capabilities are purchased and operated "
    "outside any single app—not toggled on in code."
)


def get_elite_manifest() -> List[Dict[str, str]]:
    return [
        {
            "area": "Session context",
            "in_app": "Multi-bar intraday structure, opening ranges, gaps, volume context, VWAP proxy",
            "vendor": "Full depth of book and time & sales at your broker",
        },
        {
            "area": "Risk & sizing",
            "in_app": "Position sizing from risk budget, streak statistics, sensitivity to the benchmark",
            "vendor": "Live margin, locates, and enterprise risk systems",
        },
        {
            "area": "Performance analytics",
            "in_app": "Historical paths, drawdown-aware metrics, scenario resampling",
            "vendor": "Tick-level simulation and vendor execution models",
        },
        {
            "area": "Diversification",
            "in_app": "Correlation across your watchlist",
            "vendor": "Institutional factor and portfolio risk models",
        },
        {
            "area": "Macro & catalysts",
            "in_app": "Macro and news hooks where configured",
            "vendor": "Premium research and alternative data",
        },
    ]


def correlation_matrix(
    symbols: Sequence[str],
    period: str = "3mo",
) -> Optional[pd.DataFrame]:
    """Daily return correlation for symbols (Yahoo). Returns None on failure."""
    syms = [str(s).strip().upper() for s in symbols if str(s).strip()]
    if len(syms) < 2:
        return None
    try:
        import yfinance as yf

        data = yf.download(
            syms,
            period=period,
            interval="1d",
            group_by="column",
            auto_adjust=True,
            threads=True,
            progress=False,
        )
        if data is None or data.empty:
            return None
        if isinstance(data.columns, pd.MultiIndex):
            lvl0 = data.columns.get_level_values(0)
            if "Close" in lvl0.unique():
                sub = data["Close"]
                closes = pd.DataFrame({s: sub[s] for s in syms if s in sub.columns})
            elif "Adj Close" in lvl0.unique():
                sub = data["Adj Close"]
                closes = pd.DataFrame({s: sub[s] for s in syms if s in sub.columns})
            else:
                return None
        else:
            closes = pd.DataFrame({syms[0]: data["Close"]})
        rets = closes.pct_change().dropna(how="all")
        if rets.shape[0] < 5 or rets.shape[1] < 2:
            return None
        return rets.corr()
    except Exception:
        return None


def monte_carlo_bootstrap_returns(
    trade_returns_pct: Sequence[float],
    n_sims: int = 2000,
    block_len: int = 5,
    seed: Optional[int] = 42,
) -> Dict[str, Any]:
    """
    Block bootstrap on trade return % series: distribution of terminal CAGR proxy
    (sum of returns) and max drawdown of compounded equity path per sim.
    Pass seed=None for nondeterministic RNG (from brain_config).
    """
    r = [float(x) for x in trade_returns_pct if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if len(r) < block_len + 1:
        return {"ok": False, "reason": "need more trades"}
    rng = np.random.default_rng(seed)

    terminals: List[float] = []
    max_dds: List[float] = []

    for _ in range(max(100, n_sims)):
        out: List[float] = []
        while len(out) < len(r):
            start = int(rng.integers(0, max(1, len(r) - block_len + 1)))
            out.extend(r[start : start + block_len])
        out = out[: len(r)]

        eq = 1.0
        peak = 1.0
        mdd = 0.0
        for x in out:
            eq *= 1.0 + x / 100.0
            peak = max(peak, eq)
            if peak > 0:
                mdd = max(mdd, (peak - eq) / peak * 100.0)
        terminals.append((eq - 1.0) * 100.0)
        max_dds.append(mdd)

    terminals.sort()
    max_dds.sort()
    lo, hi = int(0.05 * len(terminals)), int(0.95 * len(terminals))

    return {
        "ok": True,
        "n_trades": len(r),
        "terminal_pnl_pct_p5": round(terminals[lo], 2),
        "terminal_pnl_pct_p50": round(terminals[len(terminals) // 2], 2),
        "terminal_pnl_pct_p95": round(terminals[min(hi, len(terminals) - 1)], 2),
        "max_dd_pct_p50": round(max_dds[len(max_dds) // 2], 2),
        "max_dd_pct_p95": round(max_dds[min(int(0.95 * len(max_dds)), len(max_dds) - 1)], 2),
    }


def risk_position_shares(
    account_equity: float,
    risk_pct: float,
    entry_price: float,
    stop_price: float,
) -> Tuple[int, str]:
    """Shares from fixed % account risk and stop distance."""
    if account_equity <= 0 or risk_pct <= 0 or entry_price <= 0:
        return 0, "Enter a positive account size, risk percentage, and entry price."
    risk_dollars = account_equity * (risk_pct / 100.0)
    per_share = abs(entry_price - stop_price)
    if per_share < 1e-9:
        return 0, "Stop price must differ from entry to size a position."
    sh = int(math.floor(risk_dollars / per_share))
    return max(0, sh), ""


def kelly_criterion(
    win_rate: float,
    avg_win_r: float,
    avg_loss_r: float,
) -> Optional[float]:
    """Fractional Kelly from win rate and R multiples (loss as positive R)."""
    if win_rate <= 0 or win_rate >= 1 or avg_win_r <= 0 or avg_loss_r <= 0:
        return None
    p, q = win_rate, 1.0 - win_rate
    b = avg_win_r / avg_loss_r
    k = (p * b - q) / b
    return max(0.0, min(k, 1.0))


def beta_vs_benchmark(
    symbol: str,
    benchmark: str = "SPY",
    period: str = "1y",
) -> Optional[float]:
    """CAPM beta vs benchmark from daily returns (Yahoo)."""
    sym = str(symbol).strip().upper()
    bm = str(benchmark).strip().upper()
    if not sym or not bm:
        return None
    try:
        import yfinance as yf

        data = yf.download(
            [sym, bm],
            period=period,
            interval="1d",
            group_by="column",
            auto_adjust=True,
            threads=True,
            progress=False,
        )
        if data is None or data.empty:
            return None
        if isinstance(data.columns, pd.MultiIndex):
            lvl0 = data.columns.get_level_values(0)
            if "Close" in lvl0.unique():
                sub = data["Close"]
            elif "Adj Close" in lvl0.unique():
                sub = data["Adj Close"]
            else:
                return None
            if sym not in sub.columns or bm not in sub.columns:
                return None
            closes = pd.DataFrame({sym: sub[sym], bm: sub[bm]})
        else:
            return None
        rets = closes.pct_change().dropna()
        if len(rets) < 30:
            return None
        var_b = float(rets[bm].var())
        if var_b < 1e-18:
            return None
        return float(rets[sym].cov(rets[bm]) / var_b)
    except Exception:
        return None
