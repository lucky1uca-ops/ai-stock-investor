"""
Institutional-style price-action checklist scored from daily OHLCV (+ optional Yahoo series).

Many items (true footprint, DOM, tape, iceberg orders, cumulative delta, intraday opening
range, exchange time & sales) require tick / L2 data — those are marked in `data_gaps` and
get neutral scoring. This module still gives the brain explicit algorithms for everything
that can be approximated on daily bars.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import ta
import yfinance as yf


def _safe_vol(df: pd.DataFrame) -> pd.Series:
    v = df["Volume"] if "Volume" in df.columns else pd.Series(0.0, index=df.index)
    return pd.to_numeric(v, errors="coerce").fillna(0.0)


def _typical_price(df: pd.DataFrame) -> pd.Series:
    return (df["High"] + df["Low"] + df["Close"]) / 3.0


def _rolling_pivots(high: pd.Series, low: pd.Series, lookback: int = 3) -> tuple[list[int], list[int]]:
    """Simple swing highs / lows (centered on past bars only; last bar uses left-only pivots)."""
    swing_hi: list[int] = []
    swing_lo: list[int] = []
    h = high.to_numpy(dtype=float)
    l = low.to_numpy(dtype=float)
    n = len(h)
    for i in range(lookback, n - lookback):
        window_h = h[i - lookback : i + lookback + 1]
        window_l = l[i - lookback : i + lookback + 1]
        if h[i] == np.max(window_h):
            swing_hi.append(i)
        if l[i] == np.min(window_l):
            swing_lo.append(i)
    return swing_hi, swing_lo


def _hh_hl_ll_lh_score(high: pd.Series, low: pd.Series) -> tuple[float, list[str]]:
    """Consecutive higher highs/lows vs lower highs/lows from recent swings."""
    reasons: list[str] = []
    sh, sl = _rolling_pivots(high, low, lookback=2)
    if len(sh) < 3 or len(sl) < 3:
        return 50.0, reasons
    last_h = sh[-3:]
    last_l = sl[-3:]
    hh = all(high.iloc[last_h[i]] > high.iloc[last_h[i - 1]] for i in range(1, len(last_h)))
    hl = all(low.iloc[last_l[i]] > low.iloc[last_l[i - 1]] for i in range(1, len(last_l)))
    lh = all(high.iloc[last_h[i]] < high.iloc[last_h[i - 1]] for i in range(1, len(last_h)))
    ll = all(low.iloc[last_l[i]] < low.iloc[last_l[i - 1]] for i in range(1, len(last_l)))
    score = 50.0
    if hh and hl:
        score = 68.0
        reasons.append("Swing structure: higher highs + higher lows (uptrend)")
    elif lh and ll:
        score = 32.0
        reasons.append("Swing structure: lower highs + lower lows (downtrend)")
    else:
        reasons.append("Swing structure: mixed / transitional")
    return score, reasons


def _inside_outside_pin_engulfing(df: pd.DataFrame) -> tuple[float, list[str]]:
    """Last complete bar vs prior: inside/outside, pin (rejection), engulfing."""
    reasons: list[str] = []
    if len(df) < 3:
        return 50.0, reasons
    o, h, l, c = df["Open"], df["High"], df["Low"], df["Close"]
    i = -1
    rng = float(h.iloc[i] - l.iloc[i])
    body = abs(float(c.iloc[i] - o.iloc[i]))
    if rng <= 1e-12:
        return 50.0, reasons
    body_pct = body / rng
    upper_wick = float(h.iloc[i] - max(c.iloc[i], o.iloc[i]))
    lower_wick = float(min(c.iloc[i], o.iloc[i]) - l.iloc[i])

    score = 50.0
    # Pin bar: long wick vs body (rejection)
    if body_pct < 0.28 and max(upper_wick, lower_wick) / rng > 0.45:
        if lower_wick > upper_wick * 1.2:
            score += 12.0
            reasons.append("Pin / long lower wick (bullish rejection)")
        else:
            score -= 10.0
            reasons.append("Pin / long upper wick (bearish rejection)")

    # Inside / outside relative to bar -2
    h1, l1 = float(h.iloc[-2]), float(l.iloc[-2])
    h0, l0 = float(h.iloc[-1]), float(l.iloc[-1])
    h2, l2 = float(h.iloc[-3]), float(l.iloc[-3])
    if h0 < h1 and l0 > l1:
        score += 4.0
        reasons.append("Inside bar (compression)")
    elif h0 > h1 and l0 < l1:
        score += 3.0 if float(c.iloc[-1]) > float(o.iloc[-1]) else -3.0
        reasons.append("Outside bar (expansion)")

    # Engulfing vs prior body
    bull_e = float(c.iloc[-1]) > float(o.iloc[-1]) and float(c.iloc[-2]) < float(o.iloc[-2])
    bull_e = bull_e and float(c.iloc[-1]) >= float(o.iloc[-2]) and float(o.iloc[-1]) <= float(c.iloc[-2])
    bear_e = float(c.iloc[-1]) < float(o.iloc[-1]) and float(c.iloc[-2]) > float(o.iloc[-2])
    bear_e = bear_e and float(c.iloc[-1]) <= float(c.iloc[-2]) and float(o.iloc[-1]) >= float(c.iloc[-2])
    if bull_e:
        score += 10.0
        reasons.append("Bullish engulfing")
    elif bear_e:
        score -= 10.0
        reasons.append("Bearish engulfing")

    # Doji / spinning top
    if body_pct < 0.12:
        score *= 0.96
        reasons.append("Low-body candle (doji / spinning top — indecision)")

    return max(0.0, min(100.0, score)), reasons


def _horizontal_sr_distance(df: pd.DataFrame) -> tuple[float, list[str]]:
    """Distance from last close to 20d and 60d range edges (horizontal S/R proxy)."""
    reasons: list[str] = []
    if len(df) < 65:
        return 50.0, reasons
    last = float(df["Close"].iloc[-1])
    lo20, hi20 = float(df["Low"].tail(20).min()), float(df["High"].tail(20).max())
    lo60, hi60 = float(df["Low"].tail(60).min()), float(df["High"].tail(60).max())
    r20 = hi20 - lo20
    score = 50.0
    if r20 > 1e-9:
        pos = (last - lo20) / r20
        if pos > 0.93:
            score -= 8.0
            reasons.append("Near top of 20d range (resistance / exhaustion risk)")
        elif pos < 0.08:
            score += 7.0
            reasons.append("Near bottom of 20d range (support / value zone)")
    if hi60 > lo60:
        mid60 = (hi60 + lo60) / 2
        if last > hi60 * 0.998:
            score -= 5.0
            reasons.append("Pressing 60d highs (breakout or trap context)")
        elif last < lo60 * 1.002:
            score += 5.0
            reasons.append("Pressing 60d lows (flush / reversal hunt context)")
        elif abs(last - mid60) / (hi60 - lo60) < 0.08:
            reasons.append("Mid-range vs 60d balance area")
    return max(0.0, min(100.0, score)), reasons


def _trendline_slope_score(close: pd.Series) -> tuple[float, list[str]]:
    """Regression slope on last 35 closes — diagonal trend pressure."""
    reasons: list[str] = []
    if len(close) < 35:
        return 50.0, reasons
    y = close.iloc[-35:].to_numpy(dtype=float)
    x = np.arange(len(y), dtype=float)
    slope, _ = np.polyfit(x, y, 1)
    last = float(close.iloc[-1])
    norm = slope / max(last, 1e-9) * 100.0
    score = 50.0 + min(18.0, max(-18.0, norm * 420.0))
    if norm > 0.03:
        reasons.append("Diagonal trend: positive regression slope (support line bias)")
    elif norm < -0.03:
        reasons.append("Diagonal trend: negative regression slope (resistance line bias)")
    return max(0.0, min(100.0, score)), reasons


def _fvg_last(df: pd.DataFrame) -> tuple[float, list[str]]:
    """3-candle fair value gap: bull when newest low clears gap above oldest bar's high."""
    reasons: list[str] = []
    if len(df) < 3:
        return 50.0, reasons
    h, l = df["High"].to_numpy(), df["Low"].to_numpy()
    # Bars A=-3, B=-2, C=-1 (impulse in middle): bull FVG when Low(C) > High(A)
    bull = float(l[-1]) > float(h[-3])
    bear = float(h[-1]) < float(l[-3])
    score = 50.0
    if bull:
        score += 8.0
        reasons.append("Fair value gap (imbalance) — bullish gap context")
    elif bear:
        score -= 8.0
        reasons.append("Fair value gap (imbalance) — bearish gap context")
    return max(0.0, min(100.0, score)), reasons


def _bos_choch_simple(df: pd.DataFrame) -> tuple[float, list[str]]:
    """Break of recent swing (BOS) / change of character: close vs last swing high/low."""
    reasons: list[str] = []
    if len(df) < 30:
        return 50.0, reasons
    high, low, close = df["High"], df["Low"], df["Close"]
    sh, sl = _rolling_pivots(high, low, lookback=2)
    if not sh or not sl:
        return 50.0, reasons
    last_sh = float(high.iloc[sh[-1]])
    last_sl = float(low.iloc[sl[-1]])
    lc = float(close.iloc[-1])
    score = 50.0
    if lc > last_sh * 1.001:
        score += 10.0
        reasons.append("BOS: close above recent swing high (bullish break)")
    elif lc < last_sl * 0.999:
        score -= 10.0
        reasons.append("BOS: close below recent swing low (bearish break)")
    # CHoCH: broke prior higher low in uptrend — use second-to-last swing low
    if len(sl) >= 2:
        prev_sl = float(low.iloc[sl[-2]])
        if lc < prev_sl and float(close.iloc[-5]) > prev_sl:
            score -= 6.0
            reasons.append("CHoCH warning: broke prior swing low (character shift down)")
    return max(0.0, min(100.0, score)), reasons


def _two_leg_pullback(close: pd.Series) -> tuple[float, list[str]]:
    """Two-legged pullback in uptrend: two down closes then resume."""
    reasons: list[str] = []
    if len(close) < 15:
        return 50.0, reasons
    r = close.pct_change()
    down = (r < 0).astype(int)
    # last 10 sessions: two separate clusters of down days in an overall up 20d
    uptrend = float(close.iloc[-1]) > float(close.iloc[-20])
    if uptrend and down.iloc[-1] == 0 and down.iloc[-2] == 1 and down.iloc[-4] == 1:
        score = 58.0
        reasons.append("Two-legged pullback pattern (retracement in uptrend)")
        return score, reasons
    return 50.0, reasons


def _flush_stop_hunt(df: pd.DataFrame, vol: pd.Series) -> tuple[float, list[str]]:
    """Final flush: spike through range low, long lower wick, volume spike, close well off low."""
    reasons: list[str] = []
    if len(df) < 25:
        return 50.0, reasons
    vma = vol.rolling(20).mean().iloc[-1]
    vr = float(vol.iloc[-1] / vma) if pd.notna(vma) and float(vma) > 0 else 1.0
    lo10 = float(df["Low"].tail(10).min())
    l, h, c, o = float(df["Low"].iloc[-1]), float(df["High"].iloc[-1]), float(df["Close"].iloc[-1]), float(df["Open"].iloc[-1])
    rng = h - l
    if rng <= 1e-9:
        return 50.0, reasons
    lower_wick = min(c, o) - l
    if l <= lo10 * 1.002 and vr > 1.4 and lower_wick / rng > 0.5 and c > l + 0.45 * rng:
        reasons.append("Stop-hunt / flush signature: spike + volume + rejection close")
        return 64.0, reasons
    return 50.0, reasons


def _volume_profile_nodes(df: pd.DataFrame, vol: pd.Series, bins: int = 24) -> tuple[float, list[str]]:
    """HVN/LVN proxy: histogram volume by price over last 60 bars."""
    reasons: list[str] = []
    if len(df) < 60:
        return 50.0, reasons
    sl = df.iloc[-60:]
    vsl = vol.reindex(sl.index).fillna(0)
    tp = _typical_price(sl)
    tpa = tp.to_numpy()
    va = vsl.to_numpy()
    lo, hi = float(np.min(tpa)), float(np.max(tpa))
    if hi <= lo:
        return 50.0, reasons
    hist, edges = np.histogram(tpa, bins=bins, range=(lo, hi), weights=va)
    if hist.size < 3:
        return 50.0, reasons
    peak_idx = int(np.argmax(hist))
    # LVN = local min between peaks — use bottom tertile of non-zero bins
    nz = hist > 0
    if not nz.any():
        return 50.0, reasons
    low_vol_thresh = np.percentile(hist[nz], 25)
    last_tp = float(tpa[-1])
    bin_idx = min(bins - 1, max(0, int((last_tp - lo) / (hi - lo) * bins)))
    at_hvn = abs(bin_idx - peak_idx) <= 1
    at_lvn = hist[bin_idx] <= low_vol_thresh if hist[bin_idx] > 0 else False
    score = 50.0
    if at_lvn:
        score += 5.0
        reasons.append("Price near LVN proxy — thinner liquidity, faster moves possible")
    if at_hvn:
        score += 4.0
        reasons.append("Price near HVN proxy — high-volume node (auction magnet)")
    return max(0.0, min(100.0, score)), reasons


def _volume_spike_dry(df: pd.DataFrame, vol: pd.Series) -> tuple[float, list[str]]:
    reasons: list[str] = []
    if len(df) < 30:
        return 50.0, reasons
    vma = vol.rolling(20).mean()
    vr = float(vol.iloc[-1] / vma.iloc[-1]) if pd.notna(vma.iloc[-1]) and float(vma.iloc[-1]) > 0 else 1.0
    score = 50.0 + min(15.0, max(-12.0, (vr - 1.0) * 14.0))
    if vr > 1.6:
        reasons.append(f"Volume spike vs 20d avg ({vr:.2f}×)")
    elif vr < 0.65:
        reasons.append(f"Volume drying up vs 20d ({vr:.2f}×)")
    # Dry-up before breakout: tight range + low vol then expansion
    tr = (df["High"] - df["Low"]) / df["Close"]
    tight = float(tr.tail(5).mean()) < float(tr.tail(20).mean()) * 0.78
    if tight and vr > 1.25:
        score += 6.0
        reasons.append("Volatility squeeze + volume expansion (breakout participation)")
    return max(0.0, min(100.0, score)), reasons


def _delta_divergence_proxy_df(df: pd.DataFrame) -> tuple[float, list[str]]:
    reasons: list[str] = []
    if len(df) < 30:
        return 50.0, reasons
    signed = (df["Close"] - df["Open"]) * _safe_vol(df)
    cum5 = float(signed.tail(5).sum())
    cum20 = float(signed.tail(20).sum())
    pr = float(df["Close"].iloc[-1] / df["Close"].iloc[-6] - 1.0)
    if pr > 0.02 and cum5 < cum20 * 0.3:
        score = 42.0
        reasons.append("Delta proxy divergence: price up, signed-volume thrust fading")
        return score, reasons
    if pr < -0.02 and cum5 > abs(cum20) * 0.3:
        score = 58.0
        reasons.append("Delta proxy: positive signed volume vs weak price (absorption hint)")
        return score, reasons
    return 50.0, reasons


def _footprint_imbalance_proxy(df: pd.DataFrame) -> tuple[float, list[str]]:
    """Bid/ask imbalance proxy: close location in range × volume (not L2 footprint)."""
    reasons: list[str] = []
    if len(df) < 5:
        return 50.0, reasons
    h, l, c, o = df["High"].iloc[-1], df["Low"].iloc[-1], df["Close"].iloc[-1], df["Open"].iloc[-1]
    rng = h - l
    if rng <= 1e-9:
        return 50.0, reasons
    loc = (c - l) / rng
    score = 35.0 + loc * 45.0
    if loc > 0.72:
        reasons.append("Close near bar high — buy-pressure proxy (upper range)")
    elif loc < 0.28:
        reasons.append("Close near bar low — sell-pressure proxy (lower range)")
    return max(0.0, min(100.0, score)), reasons


def _vwap_distance(df: pd.DataFrame, vol: pd.Series) -> tuple[float, list[str]]:
    """Session VWAP unavailable on daily — use rolling volume-weighted typical (20d)."""
    reasons: list[str] = []
    if len(df) < 25:
        return 50.0, reasons
    tp = _typical_price(df)
    w = tp * vol
    cum_v = vol.rolling(20).sum()
    vw = w.rolling(20).sum() / cum_v.replace(0, np.nan)
    v = float(vw.iloc[-1])
    c = float(df["Close"].iloc[-1])
    if pd.isna(v) or v <= 0:
        return 50.0, reasons
    dist = (c - v) / v * 100.0
    score = 50.0 + min(12.0, max(-12.0, -dist * 2.2))
    if dist > 1.1:
        reasons.append(f"Extended above 20d VWAP proxy (+{dist:.2f}%)")
    elif dist < -1.1:
        reasons.append(f"Below 20d VWAP proxy ({dist:.2f}%)")
    return max(0.0, min(100.0, score)), reasons


def _rsi_bull_div(df: pd.DataFrame) -> tuple[float, list[str]]:
    """RSI bullish divergence: price lower low, RSI higher low (10d vs 20d swing)."""
    reasons: list[str] = []
    if len(df) < 35:
        return 50.0, reasons
    close = df["Close"]
    rsi = ta.momentum.RSIIndicator(close, window=14).rsi()
    p1 = float(close.iloc[-1])
    p2 = float(close.iloc[-11])
    r1 = float(rsi.iloc[-1])
    r2 = float(rsi.iloc[-11])
    if p1 < p2 * 0.995 and r1 > r2 + 2.0:
        reasons.append("RSI bullish divergence (price LL, RSI HL)")
        return 62.0, reasons
    if p1 > p2 * 1.005 and r1 < r2 - 2.0:
        reasons.append("RSI bearish divergence (price HH, RSI LH)")
        return 38.0, reasons
    return 50.0, reasons


def _mtf_session_levels(df: pd.DataFrame) -> tuple[float, list[str]]:
    """Prior bar H/L/C, weekly/monthly pivots; OR / Globex need intraday data."""
    reasons: list[str] = []
    if len(df) < 5:
        return 50.0, reasons
    prev = df.iloc[-2]
    pdh, pdl = float(prev["High"]), float(prev["Low"])
    lc = float(df["Close"].iloc[-1])
    reasons.append(f"Prior session H/L proxy: {pdh:.2f} / {pdl:.2f} (daily bar)")
    if lc > pdh:
        reasons.append("Above prior day high (continuation / breakout context)")
    elif lc < pdl:
        reasons.append("Below prior day low (breakdown / flush context)")
    # Monthly pivot from prior month
    if isinstance(df.index, pd.DatetimeIndex):
        m = df.resample("ME").agg({"High": "max", "Low": "min", "Close": "last"}).dropna()
        if len(m) >= 2:
            pm = m.iloc[-2]
            pvt = (float(pm["High"]) + float(pm["Low"]) + float(pm["Close"])) / 3.0
            r1 = 2 * pvt - float(pm["Low"])
            s1 = 2 * pvt - float(pm["High"])
            reasons.append(f"Monthly pivot (floor): P={pvt:.2f}, R1≈{r1:.2f}, S1≈{s1:.2f}")
            if abs(lc - pvt) / lc < 0.006:
                reasons.append("Near monthly pivot — key magnet")
    reasons.append("Globex / opening range / Asia–London: need intraday feed — not scored")
    score = 52.0 if lc > pdh else (48.0 if lc < pdl else 50.0)
    return score, reasons


def _yf_close_dict(symbols: list[str], period: str = "15d") -> dict[str, pd.Series]:
    """Close series per symbol from one `yf.download` (handles MultiIndex columns)."""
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
        # Columns like ('Close', 'SPY')
        for sym in symbols:
            if ("Close", sym) in raw.columns:
                out[sym] = raw[("Close", sym)].dropna()
    elif "Close" in raw.columns and len(symbols) == 1:
        out[symbols[0]] = raw["Close"].dropna()
    return out


def market_internals_score() -> tuple[float, list[str]]:
    """
    TICK, TRIN, breadth proxies when Yahoo series exist.
    ADD/VOLD/TICK MA need dedicated breadth feeds for accuracy.
    """
    reasons: list[str] = []
    syms = ["^TICK", "^TRIN", "^VIX", "ES=F", "NQ=F", "XLF", "XLE", "XLV", "SPY"]
    closes = _yf_close_dict(syms, period="15d")
    if len(closes) < 2:
        reasons.append("Market internals: Yahoo series thin — breadth layer neutral")
        return 50.0, reasons
    score = 50.0

    def _col(name: str) -> pd.Series:
        return closes.get(name, pd.Series(dtype=float))

    tick = _col("^TICK")
    trin = _col("^TRIN")
    vix = _col("^VIX")
    es = _col("ES=F")
    nq = _col("NQ=F")
    xlf, xle, spy = _col("XLF"), _col("XLE"), _col("SPY")

    if not tick.empty and len(tick.dropna()) >= 2:
        t = float(tick.iloc[-1])
        score += min(8.0, max(-8.0, t / 80.0))
        reasons.append(f"TICK last ≈ {t:.0f} (NYSE breadth pulse)")
    if not trin.empty and len(trin.dropna()) >= 2:
        tr = float(trin.iloc[-1])
        if tr > 1.25:
            score -= 5.0
            reasons.append(f"TRIN elevated ({tr:.2f}) — defensive breadth")
        elif tr < 0.75:
            score += 4.0
            reasons.append(f"TRIN low ({tr:.2f}) — broad participation")
    if not es.empty and not nq.empty and len(es) >= 5 and len(nq) >= 5:
        r_es = float(es.iloc[-1] / es.iloc[-6] - 1.0)
        r_nq = float(nq.iloc[-1] / nq.iloc[-6] - 1.0)
        if r_nq - r_es > 0.008:
            reasons.append("ES vs NQ: Nasdaq leading S&P (5d divergence)")
        elif r_es - r_nq > 0.008:
            reasons.append("ES vs NQ: S&P leading Nasdaq (5d divergence)")
    if not xlf.empty and not spy.empty and len(xlf) > 20:
        rs20 = float(xlf.iloc[-1] / xlf.iloc[-21] - 1.0) - float(spy.iloc[-1] / spy.iloc[-21] - 1.0)
        if abs(rs20) > 0.015:
            reasons.append(f"XLF 20d RS vs SPY: {rs20 * 100:+.2f}% (sector rotation hint)")
    if not xle.empty and not spy.empty and len(xle) > 20:
        rse = float(xle.iloc[-1] / xle.iloc[-21] - 1.0) - float(spy.iloc[-1] / spy.iloc[-21] - 1.0)
        if abs(rse) > 0.02:
            reasons.append(f"XLE 20d RS vs SPY: {rse * 100:+.2f}% (energy vs broad)")
    if not vix.empty and len(vix) >= 2:
        reasons.append(f"VIX level {float(vix.iloc[-1]):.1f} (term structure needs VIX futures curve — not fully modeled)")
    reasons.append("VOLD/ADD/cumulative TICK: use live breadth API for full signal")
    return max(0.0, min(100.0, score)), reasons


def _news_catalyst_proxy(symbol: str) -> tuple[float, list[str]]:
    """Float / short interest from Yahoo info when available — not a news wire."""
    reasons: list[str] = []
    if not symbol or not str(symbol).strip():
        return 50.0, reasons
    try:
        t = yf.Ticker(symbol.upper().strip())
        info = getattr(t, "info", None) or {}
        if not isinstance(info, dict):
            return 50.0, reasons
        si = info.get("shortPercentOfFloat") or info.get("short_ratio")
        fl = info.get("floatShares") or info.get("sharesOutstanding")
        if si is not None:
            reasons.append(f"Short % of float (Yahoo): {float(si) * 100:.2f}%")
        if fl is not None:
            reasons.append(f"Float / shares data present — check dilution / offering risk manually")
        avg_vol = info.get("averageVolume") or info.get("averageVolume10days")
        if avg_vol:
            reasons.append("Relative volume vs average: compare to intraday RVOL for day trades")
        reasons.append("Earnings/FDA/halts/options sweeps: require news & options feeds — not auto-scored")
    except Exception:
        pass
    return 50.0, reasons


def institutional_checklist_score(
    hist: pd.DataFrame,
    symbol: str = "",
    *,
    include_internals: bool = True,
    include_catalyst_fetch: bool = True,
) -> tuple[float, list[str], dict[str, float]]:
    """
    Aggregate 0–100 score from OHLCV-checklist + optional Yahoo internals/catalyst metadata.

    Returns:
        score, reasons (bounded), component breakdown for debugging.
    """
    reasons: list[str] = []
    gaps: list[str] = [
        "Order book/DOM, tape, T&S, iceberg, true cumulative delta, footprint L2: not in daily OHLCV",
        "Behavioral checklist (euphoria/revenge): trader discipline — not priced in",
    ]
    if hist.empty or len(hist) < 50:
        return 50.0, ["Insufficient bars for price-action checklist"], {"error": 0.0}

    df = hist.copy()
    vol = _safe_vol(df)

    w = {
        "patterns": 0.14,
        "sr_trend": 0.12,
        "structure_fvg": 0.12,
        "pull_flush": 0.06,
        "volume_nodes": 0.10,
        "volume_delta": 0.10,
        "footprint": 0.05,
        "vwap_rsi": 0.08,
        "mtf": 0.08,
        "internals": 0.10,
        "catalyst": 0.05,
    }

    s1, r1 = _inside_outside_pin_engulfing(df)
    reasons.extend(r1)
    s2, r2 = _horizontal_sr_distance(df)
    reasons.extend(r2)
    s3, r3 = _trendline_slope_score(df["Close"])
    reasons.extend(r3)
    s_sr = 0.5 * s2 + 0.5 * s3

    s4, r4 = _hh_hl_ll_lh_score(df["High"], df["Low"])
    reasons.extend(r4)
    s5, r5 = _fvg_last(df)
    reasons.extend(r5)
    s6, r6 = _bos_choch_simple(df)
    reasons.extend(r6)
    struct = 0.45 * s4 + 0.35 * s5 + 0.2 * s6

    s7, r7 = _two_leg_pullback(df["Close"])
    s8, r8 = _flush_stop_hunt(df, vol)
    reasons.extend(r7)
    reasons.extend(r8)
    pull = 0.5 * s7 + 0.5 * s8

    s9, r9 = _volume_profile_nodes(df, vol)
    s10, r10 = _volume_spike_dry(df, vol)
    reasons.extend(r9)
    reasons.extend(r10)

    s11, r11 = _delta_divergence_proxy_df(df)
    reasons.extend(r11)

    s12, r12 = _footprint_imbalance_proxy(df)
    reasons.extend(r12)

    s13, r13 = _vwap_distance(df, vol)
    s14, r14 = _rsi_bull_div(df)
    reasons.extend(r13)
    reasons.extend(r14)
    vw_rsi = 0.55 * s13 + 0.45 * s14

    s15, r15 = _mtf_session_levels(df)
    reasons.extend(r15)

    s16, r16 = (50.0, [])
    if include_internals:
        s16, r16 = market_internals_score()
    reasons.extend(r16)

    s17, r17 = (50.0, [])
    if include_catalyst_fetch and symbol:
        s17, r17 = _news_catalyst_proxy(symbol)
    reasons.extend(r17)

    raw = (
        w["patterns"] * s1
        + w["sr_trend"] * s_sr
        + w["structure_fvg"] * struct
        + w["pull_flush"] * pull
        + w["volume_nodes"] * s9
        + w["volume_delta"] * (0.6 * s10 + 0.4 * s11)
        + w["footprint"] * s12
        + w["vwap_rsi"] * vw_rsi
        + w["mtf"] * s15
        + w["internals"] * s16
        + w["catalyst"] * s17
    )
    final = float(max(0.0, min(100.0, raw)))
    reasons.append("Execution risk (size, max loss, event calendar): process — follow your plan")
    reasons.extend(gaps)

    comp = {
        "patterns": s1,
        "sr_trend": s_sr,
        "structure_fvg_bos": struct,
        "pullback_flush": pull,
        "vol_profile_spike": 0.5 * s9 + 0.5 * s10,
        "delta_proxy": s11,
        "footprint_proxy": s12,
        "vwap_rsi": vw_rsi,
        "mtf_levels": s15,
        "internals": s16,
        "catalyst_meta": s17,
    }
    return final, reasons[:28], comp


__all__ = [
    "institutional_checklist_score",
    "market_internals_score",
]
