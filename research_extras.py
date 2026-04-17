"""
Extra research UI: pro-style charts (RSI, MACD, BB, auto levels), macro strip, analyst snapshot,
pattern notes, local price alerts (JSON — no cloud).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import ta
import yfinance as yf

# Match app.py TradingView-style palette when dark
TV_BG = "#131722"
TV_PANEL = "#1e222d"
TV_TEXT = "#d1d4dc"
TV_GRID = "#2a2e39"
TV_GREEN = "#089981"
TV_RED = "#f23645"
TV_ACCENT = "#2962ff"

APP_DIR = Path(__file__).resolve().parent
ALERTS_PATH = APP_DIR / "price_alerts.json"


def fetch_macro_context() -> dict[str, Any]:
    """VIX + broad indices for macro context (Finviz/Koyfin-style strip)."""
    out: dict[str, Any] = {"vix": None, "spy": None, "qqq": None, "errors": []}
    for key, sym in (("vix", "^VIX"), ("spy", "SPY"), ("qqq", "QQQ")):
        try:
            h = yf.Ticker(sym).history(period="10d")
            if h.empty or "Close" not in h.columns:
                continue
            c = h["Close"]
            if len(c) < 2:
                continue
            chg = float(c.iloc[-1] / c.iloc[-2] - 1.0) * 100.0
            out[key] = {"last": float(c.iloc[-1]), "d1_pct": round(chg, 2)}
        except Exception as e:
            out["errors"].append(f"{sym}: {e}")
    return out


def fetch_analyst_snapshot(symbol: str) -> dict[str, Any]:
    """Yahoo-style analyst targets / counts (not investment advice)."""
    out: dict[str, Any] = {}
    try:
        info = yf.Ticker(symbol.upper().strip()).info or {}
        out["target_mean"] = info.get("targetMeanPrice") or info.get("currentPrice")
        out["target_high"] = info.get("targetHighPrice")
        out["target_low"] = info.get("targetLowPrice")
        out["recommendation"] = info.get("recommendationKey") or str(info.get("recommendationMean", ""))
        out["num_analysts"] = info.get("numberOfAnalystOpinions")
        out["forward_pe"] = info.get("forwardPE")
        eps_q = info.get("earningsQuarterlyGrowth")
        if eps_q is not None:
            out["eps_q_growth"] = round(float(eps_q) * 100, 1) if eps_q == eps_q else None
    except Exception:
        pass
    return out


def pattern_and_structure_notes(hist: pd.DataFrame, price: float) -> list[str]:
    """Lightweight pattern labels (StockCharts-style heuristics, not certified patterns)."""
    notes: list[str] = []
    if hist.empty or len(hist) < 30:
        return notes
    close = hist["Close"]
    high = hist["High"]
    low = hist["Low"]
    hi_52 = float(high.max())
    lo_52 = float(low.min())
    if hi_52 > lo_52:
        pct = (price - lo_52) / (hi_52 - lo_52) * 100.0
        notes.append(f"52-week range position ~{pct:.0f}% (0%=low, 100%=high)")
    r5 = (float(close.iloc[-1] / close.iloc[-6]) - 1.0) * 100.0 if len(close) > 5 else 0.0
    r20 = (float(close.iloc[-1] / close.iloc[-21]) - 1.0) * 100.0 if len(close) > 20 else 0.0
    if r5 > 2 and r20 > 4:
        notes.append(f"Short-term uptrend: 5d {r5:+.1f}%, 20d {r20:+.1f}%")
    elif r5 < -2 and r20 < -4:
        notes.append(f"Weakness: 5d {r5:+.1f}%, 20d {r20:+.1f}%")
    ma20 = close.rolling(20).mean().iloc[-1]
    ma50 = close.rolling(50).mean().iloc[-1] if len(close) >= 50 else None
    if ma50 is not None and pd.notna(ma50):
        if float(ma20) > float(ma50):
            notes.append("MA20 above MA50 (bullish stack on dailies)")
        else:
            notes.append("MA20 below MA50 (caution stack on dailies)")
    return notes


def _auto_levels(high: pd.Series, low: pd.Series, tail: int = 20) -> tuple[float | None, float | None]:
    if len(high) < tail:
        return None, None
    h = high.tail(tail)
    l = low.tail(tail)
    return float(h.max()), float(l.min())


def figure_pro_chart(
    chart_data: pd.DataFrame,
    symbol: str,
    *,
    show_ma: bool = True,
    show_bb: bool = True,
    show_rsi: bool = True,
    show_macd: bool = True,
    show_auto_levels: bool = True,
    dark: bool = True,
) -> go.Figure:
    """Multi-panel chart: candles, volume, optional BB/MA, RSI, MACD, rough support/resistance."""
    if chart_data.empty or not all(c in chart_data.columns for c in ("Open", "High", "Low", "Close")):
        return go.Figure()

    bg = TV_BG if dark else "white"
    paper = TV_PANEL if dark else "#F4F7FC"
    grid = TV_GRID if dark else "#E2E8F0"
    font_col = TV_TEXT if dark else "#1A202C"
    inc, dec = TV_GREEN, TV_RED

    close = chart_data["Close"]
    high = chart_data["High"]
    low = chart_data["Low"]
    nbar = len(close)
    # Avoid empty RSI/MACD/BB panels on very short history (fixes glitchy layouts on 1D etc.)
    show_bb = bool(show_bb and nbar >= 20)
    show_rsi = bool(show_rsi and nbar > 16)
    show_macd = bool(show_macd and nbar > 32)

    rows = 2 + int(show_rsi) + int(show_macd)
    rh = [0.52, 0.13]
    if show_rsi:
        rh.append(0.15)
    if show_macd:
        rh.append(0.18)
    s = sum(rh)
    rh = [x / s for x in rh]

    fig = make_subplots(
        rows=rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=rh,
    )
    row_rsi = 3 if show_rsi else None
    row_macd = 3 + int(show_rsi) if show_macd else None

    fig.add_trace(
        go.Candlestick(
            x=chart_data.index,
            open=chart_data["Open"],
            high=high,
            low=low,
            close=close,
            name=symbol,
            increasing_line_color=inc,
            increasing_fillcolor=inc,
            decreasing_line_color=dec,
            decreasing_fillcolor=dec,
        ),
        row=1,
        col=1,
    )

    if show_ma and len(close) >= 20:
        ma20 = close.rolling(20).mean()
        fig.add_trace(
            go.Scatter(x=chart_data.index, y=ma20, name="MA20", line=dict(color="#ff9800", width=1.5)),
            row=1,
            col=1,
        )

    if show_bb and len(close) >= 20:
        bb = ta.volatility.BollingerBands(close, window=20, window_dev=2)
        fig.add_trace(
            go.Scatter(x=chart_data.index, y=bb.bollinger_hband(), name="BB upper", line=dict(width=1, color="#5b8cff"), opacity=0.7),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(x=chart_data.index, y=bb.bollinger_lband(), name="BB lower", line=dict(width=1, color="#5b8cff"), opacity=0.7),
            row=1,
            col=1,
        )

    if show_auto_levels:
        res, sup = _auto_levels(high, low, tail=min(30, len(high)))
        if res is not None:
            fig.add_hline(y=res, line_dash="dot", line_color="#787b86", row=1, col=1)
        if sup is not None:
            fig.add_hline(y=sup, line_dash="dot", line_color="#787b86", row=1, col=1)

    colors = [dec if chart_data["Close"].iloc[i] < chart_data["Open"].iloc[i] else inc for i in range(len(chart_data))]
    fig.add_trace(
        go.Bar(x=chart_data.index, y=chart_data["Volume"], name="Volume", marker_color=colors, opacity=0.72),
        row=2,
        col=1,
    )

    if show_rsi and len(close) > 14 and row_rsi is not None:
        rsi = ta.momentum.RSIIndicator(close, window=14).rsi()
        fig.add_trace(
            go.Scatter(x=chart_data.index, y=rsi, name="RSI(14)", line=dict(color=TV_ACCENT, width=1.2)),
            row=row_rsi,
            col=1,
        )
        fig.add_hline(y=70, line_dash="dot", line_color="#5d606b", row=row_rsi, col=1)
        fig.add_hline(y=30, line_dash="dot", line_color="#5d606b", row=row_rsi, col=1)

    if show_macd and len(close) > 26 and row_macd is not None:
        m = ta.trend.MACD(close)
        fig.add_trace(
            go.Scatter(x=chart_data.index, y=m.macd(), name="MACD", line=dict(color="#5b8cff", width=1.2)),
            row=row_macd,
            col=1,
        )
        fig.add_trace(
            go.Scatter(x=chart_data.index, y=m.macd_signal(), name="Signal", line=dict(color="#ff9800", width=1)),
            row=row_macd,
            col=1,
        )
        fig.add_trace(
            go.Bar(x=chart_data.index, y=m.macd_diff(), name="Hist", marker_color="#787b86", opacity=0.5),
            row=row_macd,
            col=1,
        )

    fig.update_layout(
        height=520 + 90 * (int(show_rsi) + int(show_macd)),
        margin=dict(l=0, r=0, t=20, b=0),
        plot_bgcolor=bg,
        paper_bgcolor=paper,
        font=dict(color=font_col, size=11),
        xaxis_rangeslider_visible=False,
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        dragmode=False,
        # Caller should set uirevision to symbol+timeframe so view resets cleanly when range changes
        uirevision="pro-chart",
    )
    for i in range(1, rows + 1):
        fig.update_yaxes(gridcolor=grid, zerolinecolor=grid, row=i, col=1)
    fig.update_xaxes(gridcolor=grid, row=rows, col=1)
    fig.update_yaxes(title_text="Price", row=1, col=1)
    fig.update_yaxes(title_text="Vol", row=2, col=1)
    if row_rsi is not None:
        fig.update_yaxes(title_text="RSI", row=row_rsi, col=1, range=[0, 100])
    if row_macd is not None:
        fig.update_yaxes(title_text="MACD", row=row_macd, col=1)
    return fig


def mtf_snapshot(symbol: str) -> dict[str, dict[str, Any]]:
    """Multi-timeframe % change + RSI for context (TrendSpider-style, simplified)."""
    out: dict[str, dict[str, Any]] = {}
    for label, period in (("5D", "5d"), ("1M", "1mo"), ("3M", "3mo"), ("1Y", "1y")):
        try:
            df = yf.Ticker(symbol).history(period=period)
            if df.empty or len(df) < 3:
                continue
            c = df["Close"]
            chg = float(c.iloc[-1] / c.iloc[0] - 1.0) * 100.0
            rsi_s = ta.momentum.RSIIndicator(c, window=14).rsi()
            rsi_v = float(rsi_s.iloc[-1]) if pd.notna(rsi_s.iloc[-1]) else None
            out[label] = {"range_pct": round(chg, 2), "rsi14": round(rsi_v, 1) if rsi_v is not None else None}
        except Exception:
            continue
    return out


def load_alerts() -> list[dict[str, Any]]:
    if not ALERTS_PATH.exists():
        return []
    try:
        data = json.loads(ALERTS_PATH.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return data
        return list(data.get("alerts") or [])
    except (json.JSONDecodeError, OSError):
        return []


def save_alerts(alerts: list[dict[str, Any]]) -> None:
    ALERTS_PATH.write_text(json.dumps({"alerts": alerts}, indent=2), encoding="utf-8")


def list_active_alerts(symbol: str, price: float, confidence: int) -> list[str]:
    """Which saved alert rules are true right now (TC2000-style local conditions, no push)."""
    out: list[str] = []
    sym = symbol.upper().strip()
    for a in load_alerts():
        if str(a.get("symbol", "")).upper() != sym:
            continue
        kind = str(a.get("kind", ""))
        try:
            thr = float(a.get("threshold", 0))
        except (TypeError, ValueError):
            continue
        ok = False
        if kind == "price_above" and price >= thr:
            ok = True
        elif kind == "price_below" and price <= thr:
            ok = True
        elif kind == "score_above" and confidence >= thr:
            ok = True
        if ok:
            out.append(
                f"{sym}: {kind} @ threshold {thr} — now price {price:.4f}, score {confidence}"
            )
    return out
