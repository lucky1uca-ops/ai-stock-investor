"""
TrendSpider-inspired heuristics (automated TA): multi-timeframe alignment, swing structure,
channels, RSI/MACD confluence — used to rank Stock of the Day and explain picks.
Not affiliated with TrendSpider; heuristic only, not a guarantee of returns.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import ta
import yfinance as yf


def fetch_weekly_history(symbol: str, period: str = "2y") -> pd.DataFrame:
    try:
        df = yf.Ticker(symbol.upper().strip()).history(period=period, interval="1wk", auto_adjust=True)
        return df if isinstance(df, pd.DataFrame) and not df.empty else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


def _safe_series(df: pd.DataFrame, col: str) -> pd.Series:
    return df[col] if col in df.columns else pd.Series(dtype=float)


def mtf_alignment_score(daily: pd.DataFrame, weekly: pd.DataFrame) -> tuple[float, list[str]]:
    """0–100: higher-timeframe trend agreement with daily (TrendSpider MTF idea)."""
    reasons: list[str] = []
    if daily.empty or len(daily) < 60:
        return 48.0, ["Daily history short — MTF neutral"]

    dc = daily["Close"]
    dh = daily["High"]
    dl = daily["Low"]
    d_ma20 = dc.rolling(20).mean()
    d_ma50 = dc.rolling(50).mean()
    last_d = float(dc.iloc[-1])
    bull_d = last_d > float(d_ma20.iloc[-1]) and float(d_ma20.iloc[-1]) >= float(d_ma50.iloc[-1]) * 0.995

    adx_d = ta.trend.ADXIndicator(dh, dl, dc, window=14).adx().iloc[-1]
    adx_d = float(adx_d) if pd.notna(adx_d) else 16.0

    if weekly.empty or len(weekly) < 26:
        base = 58.0 if bull_d else 44.0
        reasons.append("Weekly series thin — using daily stack only")
        base += min(10.0, max(0.0, (adx_d - 18.0) * 0.35))
        return max(0.0, min(100.0, base)), reasons

    wc = weekly["Close"]
    wh = weekly["High"]
    wl = weekly["Low"]
    w_ma10 = wc.rolling(10).mean()
    w_ma30 = wc.rolling(30).mean()
    last_w = float(wc.iloc[-1])
    w10 = float(w_ma10.iloc[-1]) if pd.notna(w_ma10.iloc[-1]) else last_w
    w30 = float(w_ma30.iloc[-1]) if pd.notna(w_ma30.iloc[-1]) else last_w
    weekly_bull = last_w >= w30 * 0.99 and w10 >= w30 * 0.98

    w_adx = ta.trend.ADXIndicator(wh, wl, wc, window=14).adx().iloc[-1]
    w_adx = float(w_adx) if pd.notna(w_adx) else 15.0

    score = 48.0
    if weekly_bull and bull_d:
        score = 72.0 + min(14.0, (w_adx + adx_d) * 0.22)
        reasons.append("MTF: weekly + daily bullish (MA stack)")
    elif weekly_bull and not bull_d:
        score = 56.0
        reasons.append("MTF: weekly bullish — daily pullback / mean-revert zone")
    elif not weekly_bull and bull_d:
        score = 40.0
        reasons.append("MTF: daily strong vs weaker weekly — higher risk for swing long")
        score -= 6.0
    else:
        score = 36.0
        reasons.append("MTF: no clean weekly+daily alignment")

    score += min(8.0, max(-6.0, (float(daily["Close"].pct_change(5).sum() or 0)) * 120.0))
    return max(0.0, min(100.0, score)), reasons


def structure_and_channel_score(hist: pd.DataFrame) -> tuple[float, list[str]]:
    """Swing structure + regression trend + distance from rolling range (auto S/R proxy)."""
    reasons: list[str] = []
    if hist.empty or len(hist) < 40:
        return 45.0, ["Insufficient bars for structure"]

    close = hist["Close"]
    high = hist["High"]
    low = hist["Low"]

    l10 = float(low.tail(10).min())
    l_prev = float(low.iloc[-20:-10].min()) if len(low) >= 20 else l10
    score = 50.0
    if l10 > l_prev * 1.002:
        score += 12.0
        reasons.append("Structure: higher lows (10 vs prior 10 bars)")

    hi20 = float(high.tail(20).max())
    last = float(close.iloc[-1])
    rng = hi20 - float(low.tail(20).min())
    if rng > 1e-9:
        pos = (last - float(low.tail(20).min())) / rng
        if pos > 0.92:
            score -= 10.0
            reasons.append("Price upper zone of 20d range (extension / resistance risk)")
        elif pos < 0.18:
            score += 6.0
            reasons.append("Lower 20d range zone (potential value / bounce context)")

    if len(close) >= 35:
        y = close.iloc[-35:].to_numpy(dtype=float)
        x = np.arange(len(y), dtype=float)
        slope, intercept = np.polyfit(x, y, 1)
        norm = slope / max(last, 1e-9) * 100.0
        if norm > 0.04:
            score += min(14.0, norm * 80.0)
            reasons.append(f"35d price regression slope +{norm:.3f}%/bar (trend)")
        elif norm < -0.035:
            score -= 8.0
            reasons.append("35d regression slope negative (downtrend pressure)")

    return max(0.0, min(100.0, score)), reasons


def rsi_macd_confluence_score(hist: pd.DataFrame) -> tuple[float, list[str]]:
    """RSI regime + MACD momentum + soft divergence warning (automated TA style)."""
    reasons: list[str] = []
    if hist.empty or len(hist) < 35:
        return 48.0, []

    close = hist["Close"]
    rsi_s = ta.momentum.RSIIndicator(close, window=14).rsi()
    rsi = float(rsi_s.iloc[-1]) if pd.notna(rsi_s.iloc[-1]) else 50.0
    rsi5 = float(rsi_s.iloc[-6]) if len(rsi_s) > 6 and pd.notna(rsi_s.iloc[-6]) else rsi

    m = ta.trend.MACD(close)
    mh = m.macd_diff()
    macd_up = float(mh.iloc[-1]) > float(mh.iloc[-3]) if len(mh) > 4 else False

    score = 48.0
    if 38 <= rsi <= 62 and macd_up:
        score += 16.0
        reasons.append("RSI neutral-zone + MACD histogram rising (timing tailwind)")
    elif rsi > 74:
        score -= 12.0
        reasons.append("RSI stretched high (chase / pullback risk)")
    elif rsi < 32:
        score += 8.0
        reasons.append("RSI depressed (mean-revert / bounce context)")

    # Soft bearish divergence: price 10d high up, RSI not confirming
    p_now = float(close.iloc[-1])
    p_prev = float(close.iloc[-11]) if len(close) > 11 else p_now
    if p_now > p_prev * 1.03 and rsi < rsi5 - 3.0:
        score -= 14.0
        reasons.append("Caution: price strength vs weaker RSI (divergence-style)")

    return max(0.0, min(100.0, score)), reasons


def liquidity_tape_score(hist: pd.DataFrame) -> tuple[float, list[str]]:
    """Volume participation vs 20d (similar to existing liquidity guard, SOD-specific weight)."""
    reasons: list[str] = []
    if hist.empty or len(hist) < 25:
        return 50.0, []
    close = hist["Close"]
    vol = _safe_series(hist, "Volume")
    if vol.empty or float(vol.iloc[-1]) <= 0:
        return 50.0, []
    vma = vol.rolling(20).mean().iloc[-1]
    vr = float(vol.iloc[-1] / vma) if pd.notna(vma) and float(vma) > 0 else 1.0
    score = 50.0 + min(22.0, max(-18.0, (vr - 1.0) * 18.0))
    if vr < 0.72:
        reasons.append(f"Volume dry vs 20d avg ({vr:.2f}×) — conviction penalty")
    elif vr > 1.35:
        reasons.append(f"Volume participation strong ({vr:.2f}×)")
    return max(0.0, min(100.0, score)), reasons


def trend_spider_layer_score(
    daily: pd.DataFrame,
    weekly: pd.DataFrame,
    spy_hist: pd.DataFrame | None,
    *,
    target_pct: float,
) -> tuple[float, list[str], dict[str, float]]:
    """
    Single 0–100 score blending MTF, structure, RSI/MACD confluence, tape.
    `target_pct` reserved for future alignment with quick momentum (unused in v1 blend).
    """
    _ = target_pct  # hook for future tuning vs goal
    mtf, r1 = mtf_alignment_score(daily, weekly)
    st, r2 = structure_and_channel_score(daily)
    rm, r3 = rsi_macd_confluence_score(daily)
    lq, r4 = liquidity_tape_score(daily)

    # SPY relative strength bonus (last 20d) if aligned
    spy_b = 0.0
    if spy_hist is not None and not spy_hist.empty and len(daily) > 25:
        try:
            common = daily.index.intersection(spy_hist.index)
            if len(common) > 22:
                s20 = daily.loc[common, "Close"].iloc[-21:]
                p20 = spy_hist.loc[common, "Close"].iloc[-21:]
                rs = (float(s20.iloc[-1] / s20.iloc[0] - 1) - float(p20.iloc[-1] / p20.iloc[0] - 1)) * 100.0
                spy_b = max(-5.0, min(8.0, rs * 0.35))
                if abs(spy_b) > 0.5:
                    r1.append(f"20d RS vs SPY: {rs:+.1f}%")
        except Exception:
            pass

    raw = (
        0.34 * mtf
        + 0.26 * st
        + 0.22 * rm
        + 0.14 * lq
        + spy_b
    )
    final = float(max(0.0, min(100.0, raw)))
    all_reasons = r1 + r2 + r3 + r4
    components = {"mtf": mtf, "structure": st, "rsi_macd": rm, "liquidity": lq, "spy_adj": spy_b}
    return final, all_reasons[:12], components
