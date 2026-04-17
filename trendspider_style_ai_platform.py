#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
TrendSpider-Style AI Paper Trading Research Platform (single file)
- Paper trading only — no live brokerage routing
- FastAPI + WebSocket + embedded dashboard
- Auto trendlines / pattern heuristics / MTF confluence / composite scoring
- Risk guard + circuit breakers + paper execution + backtest endpoint

See docs/TRENDSPIDER_STYLE_BLUEPRINT.md for the design formula and modules.

Run:
  pip install fastapi "uvicorn[standard]" numpy pandas
  python trendspider_style_ai_platform.py

Open:
  http://127.0.0.1:8010
"""

from __future__ import annotations

import asyncio
import json
import math
import random
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
import uvicorn

# ===========================
# CONFIG
# ===========================
APP_NAME = "TrendSpider-Style AI Paper Platform"
HOST = "127.0.0.1"
PORT = 8010

SIM_TICK_SEC = 0.5
STREAM_BROADCAST_SEC = 1.0

SYMBOLS = [
    "SPY",
    "QQQ",
    "IWM",
    "AAPL",
    "MSFT",
    "NVDA",
    "AMD",
    "META",
    "TSLA",
    "AMZN",
    "GOOGL",
    "NFLX",
]

MAX_LOGS = 20000
INITIAL_EQUITY = 100_000.0
MAX_POS_PCT = 0.10


def utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def pct(a: float, b: float) -> float:
    return (a / b - 1.0) if b else 0.0


# ===========================
# DATA MODELS
# ===========================
@dataclass
class Candle:
    t: int
    o: float
    h: float
    l: float
    c: float
    v: float


@dataclass
class Position:
    symbol: str
    qty: int
    avg_price: float
    entry_ts: float
    entry_score: float
    trailing_stop: float
    reason: str


@dataclass
class OrderFill:
    oid: str
    symbol: str
    side: str
    qty: int
    fill_price: float
    ts: float
    reason: str


@dataclass
class SymbolState:
    symbol: str
    price: float
    spread_bps: float
    sentiment: float = 0.0
    news_impact: float = 0.0

    candles_5s: deque = field(default_factory=lambda: deque(maxlen=5000))
    candles_1m: deque = field(default_factory=lambda: deque(maxlen=5000))
    candles_5m: deque = field(default_factory=lambda: deque(maxlen=5000))
    candles_15m: deque = field(default_factory=lambda: deque(maxlen=5000))
    candles_1h: deque = field(default_factory=lambda: deque(maxlen=5000))

    vwap: float = 0.0
    avwap: float = 0.0
    cum_delta: float = 0.0
    rel_vol: float = 1.0
    atr_5m: float = 0.0
    regime: str = "CHOPPY"

    trend_score: float = 0.5
    pattern_score: float = 0.5
    pattern_label: str = "none"
    breakout_score: float = 0.5

    structure_score: float = 0.5
    momentum_score: float = 0.5
    volatility_score: float = 0.5
    flow_score: float = 0.5
    news_score: float = 0.5
    regime_score: float = 0.5
    prediction_score: float = 0.5
    confidence: float = 0.5
    agree_count: int = 0
    reasons: List[str] = field(default_factory=list)

    can_trade: bool = False
    risk_checks: Dict[str, bool] = field(default_factory=dict)


class State:
    def __init__(self) -> None:
        self.market: Dict[str, SymbolState] = {}
        self.positions: Dict[str, Position] = {}
        self.fills: List[OrderFill] = []
        self.logs: deque = deque(maxlen=MAX_LOGS)
        self.ws_clients: List[WebSocket] = []

        self.equity: float = INITIAL_EQUITY
        self.cash: float = INITIAL_EQUITY
        self.realized: float = 0.0
        self.unrealized: float = 0.0
        self.daily_start_equity: float = INITIAL_EQUITY

        self.breakers = {
            "system_halt": False,
            "portfolio_halt_new_entries": False,
            "symbol_halts": {},  # symbol -> halt_until_ts
        }

        self.last_heartbeat = {
            "ingestor": 0.0,
            "feature_engine": 0.0,
            "decision_engine": 0.0,
            "execution_engine": 0.0,
            "streamer": 0.0,
        }

    def log(self, level: str, msg: str, **kwargs: Any) -> None:
        self.logs.append({"ts": utc_iso(), "level": level.upper(), "msg": msg, "meta": kwargs})


S = State()


# ===========================
# INIT MARKET
# ===========================
def resample_candles(candles_1m: List[Candle], minutes: int) -> List[Candle]:
    if not candles_1m:
        return []
    out: List[Candle] = []
    bucket: List[Candle] = []
    for c in candles_1m:
        bucket.append(c)
        if len(bucket) == minutes:
            o = bucket[0].o
            h = max(x.h for x in bucket)
            l = min(x.l for x in bucket)
            cl = bucket[-1].c
            v = sum(x.v for x in bucket)
            t = bucket[-1].t
            out.append(Candle(t=t, o=o, h=h, l=l, c=cl, v=v))
            bucket = []
    return out


def seed_symbol(symbol: str, start_price: float) -> None:
    st = SymbolState(symbol=symbol, price=start_price, spread_bps=random.uniform(1.5, 7.0))
    t0 = int(time.time()) - 60 * 300
    p = start_price
    one_min: List[Candle] = []
    for i in range(300):
        o = p
        drift = random.uniform(-0.002, 0.002)
        c = max(1.0, o * (1 + drift))
        h = max(o, c) * (1 + random.uniform(0, 0.0015))
        l = min(o, c) * (1 - random.uniform(0, 0.0015))
        v = random.randint(20000, 250000)
        one_min.append(Candle(t=t0 + i * 60, o=o, h=h, l=l, c=c, v=v))
        p = c

    for c in one_min:
        st.candles_1m.append(c)
        for k in range(12):
            tt = c.t + k * 5
            oo = c.o if k == 0 else (st.candles_5s[-1].c if st.candles_5s else c.o)
            cc = oo * (1 + random.uniform(-0.0005, 0.0005))
            hh = max(oo, cc) * (1 + random.uniform(0, 0.0004))
            ll = min(oo, cc) * (1 - random.uniform(0, 0.0004))
            vv = max(1, int(c.v / 12 + random.randint(-300, 300)))
            st.candles_5s.append(Candle(t=tt, o=oo, h=hh, l=ll, c=cc, v=vv))

    st.candles_5m = deque(resample_candles(list(st.candles_1m), 5), maxlen=5000)
    st.candles_15m = deque(resample_candles(list(st.candles_1m), 15), maxlen=5000)
    st.candles_1h = deque(resample_candles(list(st.candles_1m), 60), maxlen=5000)

    st.price = st.candles_5s[-1].c
    st.avwap = st.candles_1m[0].c
    S.market[symbol] = st


for sym in SYMBOLS:
    seed_symbol(sym, random.uniform(50, 550))

S.log("INFO", "system_initialized", symbols=len(SYMBOLS))


# ===========================
# INDICATORS
# ===========================
def rsi(close: List[float], period: int = 14) -> float:
    if len(close) < period + 1:
        return 50.0
    deltas = np.diff(close[-(period + 1) :])
    ups = np.where(deltas > 0, deltas, 0.0)
    downs = np.where(deltas < 0, -deltas, 0.0)
    avg_gain = np.mean(ups) + 1e-9
    avg_loss = np.mean(downs) + 1e-9
    rs = avg_gain / avg_loss
    return float(100 - (100 / (1 + rs)))


def ema(vals: List[float], period: int) -> float:
    if not vals:
        return 0.0
    alpha = 2 / (period + 1)
    e = vals[0]
    for v in vals[1:]:
        e = alpha * v + (1 - alpha) * e
    return float(e)


def macd_hist(close: List[float]) -> float:
    """Histogram = MACD line - signal line on the last bar (rolling MACD series)."""
    if len(close) < 35:
        return 0.0
    macd_series: List[float] = []
    for i in range(26, len(close)):
        sl = close[: i + 1]
        macd_series.append(ema(sl, 12) - ema(sl, 26))
    if len(macd_series) < 9:
        return 0.0
    sig = ema(macd_series[-9:], 9)
    return float(macd_series[-1] - sig)


def atr(candles: List[Candle], period: int = 14) -> float:
    if len(candles) < period + 1:
        return 0.0
    trs = []
    for i in range(-period, 0):
        c = candles[i]
        p = candles[i - 1].c
        tr = max(c.h - c.l, abs(c.h - p), abs(c.l - p))
        trs.append(tr)
    return float(np.mean(trs))


def adx_proxy(candles: List[Candle], period: int = 14) -> float:
    if len(candles) < period + 1:
        return 20.0
    closes = [c.c for c in candles[-(period + 1) :]]
    steps = np.diff(closes)
    directional = abs(np.sum(np.sign(steps)))
    strength = directional / period
    return float(10 + 50 * strength)


def compute_vwap(candles: List[Candle], n: int = 60) -> float:
    if not candles:
        return 0.0
    sl = candles[-n:] if len(candles) >= n else candles
    pv = sum(c.c * c.v for c in sl)
    vv = sum(c.v for c in sl) + 1e-9
    return float(pv / vv)


def realized_vol(candles: List[Candle], n: int = 30) -> float:
    if len(candles) < n + 1:
        return 0.0
    cl = [c.c for c in candles[-(n + 1) :]]
    rets = [math.log(cl[i] / cl[i - 1]) for i in range(1, len(cl))]
    return float(np.std(rets) * math.sqrt(252 * 390))


def rel_volume(candles: List[Candle], short_n: int = 20, long_n: int = 120) -> float:
    if len(candles) < 5:
        return 1.0
    short = candles[-short_n:] if len(candles) >= short_n else candles
    long = candles[-long_n:] if len(candles) >= long_n else candles
    sv = np.mean([c.v for c in short]) + 1e-9
    lv = np.mean([c.v for c in long]) + 1e-9
    return float(sv / lv)


def cumulative_delta_proxy(candles: List[Candle], n: int = 60) -> float:
    if not candles:
        return 0.0
    sl = candles[-n:] if len(candles) >= n else candles
    d = 0.0
    for c in sl:
        d += c.v if c.c >= c.o else -c.v
    return float(d)


# ===========================
# STRUCTURE & PATTERN ENGINE
# ===========================
def pivot_points(
    candles: List[Candle], left: int = 3, right: int = 3
) -> Tuple[List[Tuple[int, float]], List[Tuple[int, float]]]:
    highs: List[Tuple[int, float]] = []
    lows: List[Tuple[int, float]] = []
    if len(candles) < left + right + 5:
        return highs, lows
    arr_h = [c.h for c in candles]
    arr_l = [c.l for c in candles]
    for i in range(left, len(candles) - right):
        hh = arr_h[i]
        ll = arr_l[i]
        if hh == max(arr_h[i - left : i + right + 1]):
            highs.append((i, hh))
        if ll == min(arr_l[i - left : i + right + 1]):
            lows.append((i, ll))
    return highs, lows


def linear_fit_score(points: List[Tuple[int, float]]) -> Tuple[float, float, float]:
    if len(points) < 2:
        return 0.0, 0.0, 0.0
    x = np.array([p[0] for p in points], dtype=float)
    y = np.array([p[1] for p in points], dtype=float)
    a = np.vstack([x, np.ones(len(x))]).T
    m, b = np.linalg.lstsq(a, y, rcond=None)[0]
    yhat = m * x + b
    ss_res = np.sum((y - yhat) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2) + 1e-9
    r2 = 1 - ss_res / ss_tot
    fit = float(clamp(r2, 0.0, 1.0))
    return float(m), float(b), fit


def detect_structure_and_pattern(
    candles: List[Candle],
) -> Tuple[float, float, str, float, List[str]]:
    reasons: List[str] = []
    if len(candles) < 80:
        return 0.5, 0.5, "none", 0.5, reasons

    highs, lows = pivot_points(candles[-120:], 3, 3)
    if len(highs) < 3 or len(lows) < 3:
        return 0.5, 0.45, "none", 0.5, reasons

    ph = highs[-8:]
    pl = lows[-8:]

    mh, bh, fh = linear_fit_score(ph)
    ml, bl, fl = linear_fit_score(pl)

    slope_consistency = 1.0 - min(1.0, abs(mh - ml) / (abs(mh) + abs(ml) + 1e-9))
    directional = 0.5 + 0.5 * np.tanh((mh + ml) * 20)
    trend_score = float(clamp(0.4 * fh + 0.4 * fl + 0.2 * slope_consistency, 0, 1))
    if directional > 0.62:
        reasons.append("trend_up_structure")
    elif directional < 0.38:
        reasons.append("trend_down_structure")

    pattern_label = "none"
    pattern_score = 0.45
    converging = (mh < 0 and ml > 0) or (abs(mh) < abs(ml) * 0.6 or abs(ml) < abs(mh) * 0.6)
    near_parallel = abs(mh - ml) < (abs(mh) + abs(ml) + 1e-9) * 0.35

    if converging and fh > 0.4 and fl > 0.4:
        pattern_label = "triangle_or_wedge"
        pattern_score = float(clamp((fh + fl) / 2, 0, 1))
        reasons.append("pattern_converging_lines")
    elif near_parallel and fh > 0.45 and fl > 0.45:
        pattern_label = "channel"
        pattern_score = float(clamp((fh + fl) / 2, 0, 1))
        reasons.append("pattern_channel")

    idx = len(candles[-120:]) - 1
    upper = mh * idx + bh
    lower = ml * idx + bl
    last = candles[-1].c
    width = abs(upper - lower) + 1e-9

    if last > upper:
        breakout_score = float(clamp(0.5 + min(0.5, (last - upper) / width * 3), 0, 1))
        reasons.append("breakout_above_structure")
    elif last < lower:
        breakout_score = float(clamp(0.5 + min(0.5, (lower - last) / width * 3), 0, 1))
        reasons.append("breakdown_below_structure")
    else:
        d_up = abs(last - upper) / width
        d_lo = abs(last - lower) / width
        breakout_score = float(clamp(1 - min(d_up, d_lo), 0, 1) * 0.6)

    return trend_score, pattern_score, pattern_label, breakout_score, reasons


# ===========================
# MTF CONFLUENCE ENGINE
# ===========================
def timeframe_signal(candles: List[Candle]) -> Dict[str, float]:
    if len(candles) < 40:
        return {"momentum": 0.5, "trend": 0.5, "vol": 0.5}
    close = [c.c for c in candles]
    r = rsi(close, 14)
    m = macd_hist(close)
    a = adx_proxy(candles, 14)
    rv = realized_vol(candles, 30)
    at = atr(candles, 14)

    mom = 0.5
    mom += 0.2 * np.tanh((r - 50) / 15)
    mom += 0.2 * np.tanh(m * 20)
    mom += 0.1 * np.tanh((close[-1] - ema(close[-20:], 20)) / max(1e-9, close[-1]) * 20)
    mom = float(clamp(mom, 0, 1))

    tr = float(clamp(0.3 + 0.7 * min(1.0, a / 50), 0, 1))

    vol = 0.5 + 0.25 * np.tanh((rv - 0.6) / 0.4) - 0.15 * np.tanh((at / max(1e-9, close[-1])) * 200 - 1.0)
    vol = float(clamp(vol, 0, 1))

    return {"momentum": mom, "trend": tr, "vol": vol}


def mtf_confluence(st: SymbolState) -> Dict[str, float]:
    s5 = timeframe_signal(list(st.candles_5m))
    s15 = timeframe_signal(list(st.candles_15m))
    s1h = timeframe_signal(list(st.candles_1h))

    w5, w15, w1h = 0.25, 0.4, 0.35
    momentum = w5 * s5["momentum"] + w15 * s15["momentum"] + w1h * s1h["momentum"]
    trend = w5 * s5["trend"] + w15 * s15["trend"] + w1h * s1h["trend"]
    vol = w5 * s5["vol"] + w15 * s15["vol"] + w1h * s1h["vol"]

    agreement = 0
    agreement += 1 if s5["momentum"] > 0.55 else 0
    agreement += 1 if s15["momentum"] > 0.55 else 0
    agreement += 1 if s1h["momentum"] > 0.55 else 0

    return {
        "momentum": float(clamp(momentum, 0, 1)),
        "trend": float(clamp(trend, 0, 1)),
        "vol": float(clamp(vol, 0, 1)),
        "mtf_agree": agreement,
    }


# ===========================
# REGIME + SCORING ENGINE
# ===========================
def classify_regime(st: SymbolState) -> str:
    rv = st.atr_5m / max(1e-9, st.price)
    tr = st.trend_score
    if rv < 0.003 and tr > 0.6:
        return "LOW_VOL_TREND"
    if rv > 0.012:
        return "HIGH_VOL_MEAN_REVERT"
    return "CHOPPY"


def prediction_engine(st: SymbolState) -> None:
    reasons: List[str] = []

    structure = 0.45 * st.trend_score + 0.30 * st.pattern_score + 0.25 * st.breakout_score
    if st.breakout_score > 0.62:
        reasons.append("structure_breakout_strength")

    mtf = mtf_confluence(st)
    momentum = 0.65 * mtf["momentum"] + 0.35 * mtf["trend"]
    if mtf["mtf_agree"] >= 2:
        reasons.append("mtf_momentum_confluence")

    rv = realized_vol(list(st.candles_1m), 30)
    vol = 0.5 + 0.35 * np.tanh((rv - 0.6) / 0.6)
    vol = float(clamp(vol, 0, 1))
    if vol > 0.65:
        reasons.append("volatility_expansion")

    flow = 0.5 + 0.25 * np.tanh(st.cum_delta / 200000.0) + 0.15 * np.tanh((st.rel_vol - 1.0) * 1.2)
    flow = float(clamp(flow, 0, 1))
    if flow > 0.62:
        reasons.append("flow_positive_delta_relvol")

    news = float(clamp(0.5 + 0.35 * st.sentiment + 0.15 * np.tanh(st.news_impact * 2), 0, 1))
    if abs(st.news_impact) > 0.4:
        reasons.append("news_catalyst")

    st.regime = classify_regime(st)
    regime_map = {"LOW_VOL_TREND": 0.72, "HIGH_VOL_MEAN_REVERT": 0.58, "CHOPPY": 0.45}
    regime_score = regime_map[st.regime]
    if st.regime == "CHOPPY":
        reasons.append("regime_choppy_penalty")

    score = (
        0.30 * structure
        + 0.20 * momentum
        + 0.15 * vol
        + 0.15 * flow
        + 0.10 * news
        + 0.10 * regime_score
    )

    if st.regime == "CHOPPY":
        score = 0.85 * score + 0.15 * structure

    agree = 0
    agree += 1 if structure > 0.60 else 0
    agree += 1 if momentum > 0.58 else 0
    agree += 1 if vol > 0.55 else 0
    agree += 1 if flow > 0.58 else 0
    agree += 1 if news > 0.55 else 0

    st.structure_score = float(clamp(structure, 0, 1))
    st.momentum_score = float(clamp(momentum, 0, 1))
    st.volatility_score = float(clamp(vol, 0, 1))
    st.flow_score = float(clamp(flow, 0, 1))
    st.news_score = float(clamp(news, 0, 1))
    st.regime_score = float(clamp(regime_score, 0, 1))
    st.prediction_score = float(clamp(score, 0, 1))
    st.confidence = st.prediction_score
    st.agree_count = agree
    st.reasons = reasons[:8]


# ===========================
# RISK + BREAKERS
# ===========================
def update_equity() -> None:
    unreal = 0.0
    for sym, pos in S.positions.items():
        px = S.market[sym].price
        unreal += (px - pos.avg_price) * pos.qty
    S.unrealized = unreal
    S.equity = S.cash + sum(S.market[s].price * p.qty for s, p in S.positions.items())


def drawdown_pct() -> float:
    if S.daily_start_equity <= 0:
        return 0.0
    return (S.equity - S.daily_start_equity) / S.daily_start_equity


def symbol_halted(sym: str) -> bool:
    until = S.breakers["symbol_halts"].get(sym, 0)
    return time.time() < until


def evaluate_breakers() -> None:
    dd = drawdown_pct()
    if dd <= -0.04 and not S.breakers["system_halt"]:
        S.breakers["system_halt"] = True
        S.log("CRITICAL", "breaker_system_halt", drawdown=round(dd, 6))
    elif dd <= -0.02:
        S.breakers["portfolio_halt_new_entries"] = True
    else:
        S.breakers["portfolio_halt_new_entries"] = False

    for sym, st in S.market.items():
        c1m = list(st.candles_1m)
        if len(c1m) >= 3:
            move2m = pct(c1m[-1].c, c1m[-3].c)
            if abs(move2m) >= 0.05 and abs(st.news_impact) < 0.35:
                S.breakers["symbol_halts"][sym] = time.time() + 300
                S.log("WARN", "breaker_symbol_halt", symbol=sym, move2m=round(move2m, 5), halt_sec=300)

    spy = S.market.get("SPY")
    if spy and len(spy.candles_1m) >= 6:
        spy5m = pct(spy.candles_1m[-1].c, spy.candles_1m[-6].c)
        if spy5m <= -0.02 and not S.breakers["system_halt"]:
            S.breakers["system_halt"] = True
            S.log("CRITICAL", "breaker_defcon1_spy", spy5m=round(spy5m, 5))


def pretrade_checks(st: SymbolState) -> Tuple[bool, Dict[str, bool]]:
    checks: Dict[str, bool] = {}
    checks["system_not_halted"] = not S.breakers["system_halt"]
    checks["portfolio_entries_allowed"] = not S.breakers["portfolio_halt_new_entries"]
    checks["symbol_not_halted"] = not symbol_halted(st.symbol)
    checks["spread_ok"] = st.spread_bps < 45
    checks["liquidity_ok"] = (
        np.mean([c.v for c in list(st.candles_1m)[-5:]]) > 1000 if len(st.candles_1m) >= 5 else True
    )
    checks["score_ok"] = st.prediction_score > 0.68
    checks["agreement_ok"] = st.agree_count >= 3
    checks["choppy_block"] = not (st.regime == "CHOPPY" and st.prediction_score < 0.75)
    ok = all(checks.values())
    return ok, checks


def size_position(st: SymbolState) -> int:
    p = st.confidence
    b = 1.2
    kelly = (p * b - (1 - p)) / max(1e-9, b)
    kelly = clamp(kelly, 0.0, 0.25)

    frac = min(MAX_POS_PCT, kelly)
    if st.regime == "HIGH_VOL_MEAN_REVERT":
        frac *= 0.7
    if st.regime == "CHOPPY":
        frac *= 0.5

    dollars = S.equity * frac
    qty = int(dollars // max(1e-9, st.price))
    return max(0, qty)


# ===========================
# PAPER EXECUTION
# ===========================
def place_paper_buy(st: SymbolState, qty: int, reason: str) -> Optional[OrderFill]:
    if qty <= 0:
        return None
    slip = (st.spread_bps / 10000.0) * random.uniform(0.2, 0.8)
    fill = st.price * (1 + slip)
    cost = fill * qty
    if cost > S.cash:
        return None

    S.cash -= cost
    if st.symbol in S.positions:
        p = S.positions[st.symbol]
        new_qty = p.qty + qty
        p.avg_price = (p.avg_price * p.qty + fill * qty) / max(1, new_qty)
        p.qty = new_qty
        p.trailing_stop = max(p.trailing_stop, fill - 2 * max(1e-9, st.atr_5m))
    else:
        S.positions[st.symbol] = Position(
            symbol=st.symbol,
            qty=qty,
            avg_price=fill,
            entry_ts=time.time(),
            entry_score=st.prediction_score,
            trailing_stop=fill - 2 * max(1e-9, st.atr_5m),
            reason=reason,
        )

    oid = f"PB-{int(time.time() * 1000)}-{st.symbol}-B"
    fill_rec = OrderFill(oid=oid, symbol=st.symbol, side="BUY", qty=qty, fill_price=fill, ts=time.time(), reason=reason)
    S.fills.append(fill_rec)
    S.log("INFO", "paper_fill_buy", symbol=st.symbol, qty=qty, fill=round(fill, 4), reason=reason)
    return fill_rec


def place_paper_sell(symbol: str, qty: int, reason: str) -> Optional[OrderFill]:
    pos = S.positions.get(symbol)
    if not pos or qty <= 0:
        return None
    qty = min(qty, pos.qty)
    px = S.market[symbol].price
    slip = (S.market[symbol].spread_bps / 10000.0) * random.uniform(0.2, 0.8)
    fill = px * (1 - slip)
    proceeds = fill * qty
    S.cash += proceeds

    pnl = (fill - pos.avg_price) * qty
    S.realized += pnl
    pos.qty -= qty

    oid = f"PB-{int(time.time() * 1000)}-{symbol}-S"
    fill_rec = OrderFill(oid=oid, symbol=symbol, side="SELL", qty=qty, fill_price=fill, ts=time.time(), reason=reason)
    S.fills.append(fill_rec)
    S.log("INFO", "paper_fill_sell", symbol=symbol, qty=qty, fill=round(fill, 4), pnl=round(pnl, 2), reason=reason)

    if pos.qty <= 0:
        del S.positions[symbol]
    return fill_rec


def manage_open_positions() -> None:
    for sym in list(S.positions.keys()):
        pos = S.positions[sym]
        st = S.market[sym]
        px = st.price

        new_ts = px - 2 * max(1e-9, st.atr_5m)
        pos.trailing_stop = max(pos.trailing_stop, new_ts)

        if px <= pos.trailing_stop:
            place_paper_sell(sym, pos.qty, "TRAILING_STOP")
            continue

        if st.confidence < max(0.35, pos.entry_score - 0.22):
            place_paper_sell(sym, pos.qty, "CONFIDENCE_DECAY")
            continue

        if time.time() - pos.entry_ts > 45 * 60:
            flat = abs(pct(px, pos.avg_price)) <= 0.002
            if flat:
                place_paper_sell(sym, pos.qty, "TIME_STOP_DEAD_MONEY")


# ===========================
# BACKTEST
# ===========================
def backtest_symbol(symbol: str, n_bars: int = 800) -> Dict[str, Any]:
    st = S.market[symbol]
    bars = list(st.candles_1m)[-n_bars:]
    if len(bars) < 200:
        return {"error": "not enough bars"}

    eq = 100_000.0
    cash = eq
    qty = 0
    entry = 0.0
    trades = 0
    wins = 0
    rets: List[float] = []

    for i in range(120, len(bars)):
        w = bars[: i + 1]
        c = w[-1].c

        trend, pat, label, bo, _ = detect_structure_and_pattern(w[-120:])
        closes = [x.c for x in w]
        mom = 0.5 + 0.3 * np.tanh((rsi(closes, 14) - 50) / 15) + 0.2 * np.tanh(macd_hist(closes) * 20)
        mom = float(clamp(mom, 0, 1))
        score = 0.55 * trend + 0.25 * bo + 0.20 * mom

        enter = score > 0.68 and qty == 0
        exit_ = score < 0.45 and qty > 0

        if enter:
            alloc = eq * 0.08
            qty = int(alloc // c)
            if qty > 0:
                cash -= qty * c
                entry = c
                trades += 1
        elif exit_ and qty > 0:
            cash += qty * c
            pnl = (c - entry) * qty
            if pnl > 0:
                wins += 1
            rets.append((c / entry) - 1)
            qty = 0

    if qty > 0:
        c = bars[-1].c
        cash += qty * c
        pnl = (c - entry) * qty
        if pnl > 0:
            wins += 1
        rets.append((c / entry) - 1)
        qty = 0

    eq_final = cash
    total_ret = (eq_final / 100_000.0 - 1) * 100
    sharpe = 0.0
    if len(rets) > 1 and np.std(rets) > 0:
        sharpe = float((np.mean(rets) / np.std(rets)) * np.sqrt(252))

    return {
        "symbol": symbol,
        "trades": trades,
        "win_rate_pct": round(100 * wins / max(1, trades), 2),
        "total_return_pct": round(total_ret, 2),
        "sharpe": round(sharpe, 3),
    }


# ===========================
# ENGINE LOOPS
# ===========================
def rollup_5s_to_1m(st: SymbolState) -> None:
    arr = list(st.candles_5s)
    if len(arr) < 12:
        return
    last12 = arr[-12:]
    c = Candle(
        t=last12[-1].t,
        o=last12[0].o,
        h=max(x.h for x in last12),
        l=min(x.l for x in last12),
        c=last12[-1].c,
        v=sum(x.v for x in last12),
    )
    if not st.candles_1m or c.t - st.candles_1m[-1].t >= 60:
        st.candles_1m.append(c)


def refresh_higher_tf(st: SymbolState) -> None:
    one = list(st.candles_1m)
    st.candles_5m = deque(resample_candles(one, 5), maxlen=5000)
    st.candles_15m = deque(resample_candles(one, 15), maxlen=5000)
    st.candles_1h = deque(resample_candles(one, 60), maxlen=5000)


def feature_update(st: SymbolState) -> None:
    c1m = list(st.candles_1m)
    st.vwap = compute_vwap(c1m, 80)
    st.avwap = st.avwap if st.avwap > 0 else (c1m[0].c if c1m else st.price)
    st.cum_delta = cumulative_delta_proxy(c1m, 80)
    st.rel_vol = rel_volume(c1m, 20, 120)
    st.atr_5m = atr(list(st.candles_5m), 14)

    tr, pa, pl, bo, _rs = detect_structure_and_pattern(list(st.candles_5m))
    st.trend_score = tr
    st.pattern_score = pa
    st.pattern_label = pl
    st.breakout_score = bo


def simulate_tick(st: SymbolState) -> None:
    last = st.candles_5s[-1].c if st.candles_5s else st.price

    spy_bias = 0.0
    spy = S.market.get("SPY")
    if spy and len(spy.candles_1m) >= 2:
        spy_bias = pct(spy.candles_1m[-1].c, spy.candles_1m[-2].c) * 0.4

    drift = random.uniform(-0.0018, 0.0018) + spy_bias
    jump = random.uniform(-0.01, 0.01) if random.random() < 0.015 else 0.0
    c = max(1.0, last * (1 + drift + jump))
    o = last
    h = max(o, c) * (1 + random.uniform(0, 0.001))
    l = min(o, c) * (1 - random.uniform(0, 0.001))
    v = random.randint(500, 10000)

    if random.random() < 0.01:
        st.news_impact = random.uniform(-1, 1)
        st.sentiment = clamp(st.sentiment * 0.7 + st.news_impact * 0.45, -1, 1)
        S.log("INFO", "news_pulse", symbol=st.symbol, impact=round(st.news_impact, 3), sentiment=round(st.sentiment, 3))
    else:
        st.news_impact *= 0.90
        st.sentiment *= 0.985

    t = int(time.time())
    st.candles_5s.append(Candle(t=t, o=o, h=h, l=l, c=c, v=v))
    st.price = c
    st.spread_bps = clamp(st.spread_bps + random.uniform(-0.4, 0.4), 1.0, 60.0)


async def ingestor_loop() -> None:
    while True:
        S.last_heartbeat["ingestor"] = time.time()
        for _sym, st in S.market.items():
            simulate_tick(st)
            rollup_5s_to_1m(st)
        await asyncio.sleep(SIM_TICK_SEC)


async def feature_loop() -> None:
    while True:
        S.last_heartbeat["feature_engine"] = time.time()
        for st in S.market.values():
            refresh_higher_tf(st)
            feature_update(st)
        await asyncio.sleep(1.0)


async def decision_loop() -> None:
    while True:
        S.last_heartbeat["decision_engine"] = time.time()
        evaluate_breakers()
        for st in S.market.values():
            prediction_engine(st)
            ok, checks = pretrade_checks(st)
            st.can_trade = ok
            st.risk_checks = checks
        await asyncio.sleep(1.0)


async def execution_loop() -> None:
    while True:
        S.last_heartbeat["execution_engine"] = time.time()

        for st in S.market.values():
            if st.can_trade and st.symbol not in S.positions:
                qty = size_position(st)
                if qty > 0:
                    reason = "|".join(st.reasons[:4]) if st.reasons else "score_trigger"
                    place_paper_buy(st, qty, reason)

        manage_open_positions()
        update_equity()
        await asyncio.sleep(1.0)


async def streamer_loop() -> None:
    while True:
        S.last_heartbeat["streamer"] = time.time()
        payload: Dict[str, Any] = {
            "ts": utc_iso(),
            "system": {
                "equity": round(S.equity, 2),
                "cash": round(S.cash, 2),
                "realized": round(S.realized, 2),
                "unrealized": round(S.unrealized, 2),
                "drawdown_pct": round(drawdown_pct() * 100, 3),
                "breakers": {
                    "system_halt": S.breakers["system_halt"],
                    "portfolio_halt_new_entries": S.breakers["portfolio_halt_new_entries"],
                    "symbol_halts": {k: v for k, v in S.breakers["symbol_halts"].items()},
                },
                "heartbeat_age_sec": {k: round(time.time() - v, 2) for k, v in S.last_heartbeat.items()},
            },
            "symbols": [],
            "positions": [],
            "fills": [
                {
                    "oid": f.oid,
                    "symbol": f.symbol,
                    "side": f.side,
                    "qty": f.qty,
                    "fill_price": round(f.fill_price, 4),
                    "ts": f.ts,
                    "reason": f.reason,
                }
                for f in S.fills[-40:]
            ],
            "logs": list(S.logs)[-120:],
        }

        for st in S.market.values():
            payload["symbols"].append(
                {
                    "symbol": st.symbol,
                    "price": round(st.price, 4),
                    "spread_bps": round(st.spread_bps, 2),
                    "sentiment": round(st.sentiment, 4),
                    "news_impact": round(st.news_impact, 4),
                    "regime": st.regime,
                    "pattern_label": st.pattern_label,
                    "scores": {
                        "structure": round(st.structure_score, 4),
                        "momentum": round(st.momentum_score, 4),
                        "volatility": round(st.volatility_score, 4),
                        "flow": round(st.flow_score, 4),
                        "news": round(st.news_score, 4),
                        "regime": round(st.regime_score, 4),
                        "prediction": round(st.prediction_score, 4),
                        "confidence": round(st.confidence, 4),
                        "agree_count": st.agree_count,
                    },
                    "reasons": st.reasons[:6],
                    "can_trade": st.can_trade,
                    "risk_checks": st.risk_checks,
                }
            )

        for sym, pos in S.positions.items():
            px = S.market[sym].price
            payload["positions"].append(
                {
                    "symbol": sym,
                    "qty": pos.qty,
                    "avg_price": round(pos.avg_price, 4),
                    "mark": round(px, 4),
                    "upl": round((px - pos.avg_price) * pos.qty, 2),
                    "trailing_stop": round(pos.trailing_stop, 4),
                    "entry_score": round(pos.entry_score, 4),
                    "reason": pos.reason,
                }
            )

        dead: List[WebSocket] = []
        for ws in S.ws_clients:
            try:
                await ws.send_text(json.dumps(payload))
            except Exception:
                dead.append(ws)
        for d in dead:
            if d in S.ws_clients:
                S.ws_clients.remove(d)

        await asyncio.sleep(STREAM_BROADCAST_SEC)


# ===========================
# FASTAPI
# ===========================
app = FastAPI(title=APP_NAME)


@app.on_event("startup")
async def startup() -> None:
    S.log("INFO", "startup", app=APP_NAME)
    asyncio.create_task(ingestor_loop())
    asyncio.create_task(feature_loop())
    asyncio.create_task(decision_loop())
    asyncio.create_task(execution_loop())
    asyncio.create_task(streamer_loop())


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "ok": True,
        "app": APP_NAME,
        "symbols": len(S.market),
        "equity": round(S.equity, 2),
        "system_halt": S.breakers["system_halt"],
    }


@app.get("/symbols")
def symbols() -> Dict[str, List[str]]:
    return {"symbols": sorted(list(S.market.keys()))}


@app.get("/snapshot/{symbol}")
def snapshot(symbol: str) -> Any:
    st = S.market.get(symbol.upper())
    if not st:
        return JSONResponse({"error": "symbol not found"}, status_code=404)
    return {
        "symbol": st.symbol,
        "price": st.price,
        "regime": st.regime,
        "pattern": st.pattern_label,
        "scores": {
            "structure": st.structure_score,
            "momentum": st.momentum_score,
            "volatility": st.volatility_score,
            "flow": st.flow_score,
            "news": st.news_score,
            "regime": st.regime_score,
            "prediction": st.prediction_score,
            "confidence": st.confidence,
        },
        "reasons": st.reasons,
        "can_trade": st.can_trade,
        "risk_checks": st.risk_checks,
    }


@app.get("/candles/{symbol}/{tf}")
def candles(symbol: str, tf: str = "1m", limit: int = 300) -> Any:
    st = S.market.get(symbol.upper())
    if not st:
        return JSONResponse({"error": "symbol not found"}, status_code=404)
    mp = {
        "5s": st.candles_5s,
        "1m": st.candles_1m,
        "5m": st.candles_5m,
        "15m": st.candles_15m,
        "1h": st.candles_1h,
    }
    if tf not in mp:
        return JSONResponse({"error": "invalid tf"}, status_code=400)
    arr = list(mp[tf])[-limit:]
    return {"symbol": st.symbol, "tf": tf, "candles": [c.__dict__ for c in arr]}


@app.get("/portfolio")
def portfolio() -> Dict[str, Any]:
    return {
        "equity": round(S.equity, 2),
        "cash": round(S.cash, 2),
        "realized": round(S.realized, 2),
        "unrealized": round(S.unrealized, 2),
        "positions": [
            {
                "symbol": p.symbol,
                "qty": p.qty,
                "avg_price": round(p.avg_price, 4),
                "mark": round(S.market[p.symbol].price, 4),
                "upl": round((S.market[p.symbol].price - p.avg_price) * p.qty, 2),
                "trailing_stop": round(p.trailing_stop, 4),
                "entry_score": round(p.entry_score, 4),
                "reason": p.reason,
            }
            for p in S.positions.values()
        ],
    }


@app.post("/control/halt")
def halt() -> Dict[str, Any]:
    S.breakers["system_halt"] = True
    S.log("CRITICAL", "manual_halt_triggered")
    return {"ok": True, "system_halt": True}


@app.post("/control/resume")
def resume() -> Dict[str, Any]:
    S.breakers["system_halt"] = False
    S.breakers["portfolio_halt_new_entries"] = False
    S.log("WARN", "manual_resume_triggered")
    return {"ok": True, "system_halt": False}


@app.post("/control/flatten")
def flatten() -> Dict[str, Any]:
    syms = list(S.positions.keys())
    for s in syms:
        qty = S.positions[s].qty
        place_paper_sell(s, qty, "MANUAL_FLATTEN")
    update_equity()
    S.log("WARN", "manual_flatten_all")
    return {"ok": True, "positions": len(S.positions)}


@app.get("/backtest/{symbol}")
def backtest(symbol: str) -> Any:
    symbol = symbol.upper()
    if symbol not in S.market:
        return JSONResponse({"error": "symbol not found"}, status_code=404)
    return backtest_symbol(symbol)


@app.get("/logs")
def logs(limit: int = 200) -> Dict[str, Any]:
    return {"logs": list(S.logs)[-limit:]}


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    S.ws_clients.append(ws)
    try:
        while True:
            _ = await ws.receive_text()
    except WebSocketDisconnect:
        if ws in S.ws_clients:
            S.ws_clients.remove(ws)


DASH = r"""<!doctype html>
<html><head><meta charset="utf-8"/><title>TrendSpider-Style AI Paper Platform</title>
<style>
body{margin:0;background:#0b1220;color:#dce7ff;font-family:Inter,Arial,sans-serif}
.top{display:grid;grid-template-columns:repeat(6,1fr);gap:8px;padding:8px}
.card{background:#111a2e;border:1px solid #223355;border-radius:10px;padding:8px}
.layout{display:grid;grid-template-columns:290px 1fr 360px;gap:8px;padding:8px;height:calc(100vh - 78px)}
.left,.center,.right{overflow:auto}
.sym{border:1px solid #2a3c63;border-radius:8px;padding:6px;margin-bottom:6px;cursor:pointer;background:#0f1730}
.sym.active{border-color:#69a3ff}
.bar{height:8px;background:#1e2a46;border-radius:999px;overflow:hidden}
.fill{height:100%}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.logs{font-family:ui-monospace,Menlo,monospace;font-size:12px;max-height:260px;overflow:auto}
.pill{display:inline-block;padding:2px 8px;border-radius:999px;font-size:12px}
.ok{background:#163b2a;color:#86efac}
.bad{background:#3f1d1d;color:#fca5a5}
button{background:#1f2f54;border:1px solid #334d80;color:#dce7ff;border-radius:8px;padding:8px;cursor:pointer}
button:hover{filter:brightness(1.1)}
svg{width:100%;height:360px;background:#091022;border-radius:8px}
table{width:100%;border-collapse:collapse;font-size:12px}
th,td{border-bottom:1px solid #223355;padding:6px;text-align:left}
</style></head><body>
<div class="top">
<div class="card">Equity<br><b id="eq">-</b></div>
<div class="card">Cash<br><b id="cash">-</b></div>
<div class="card">Realized<br><b id="real">-</b></div>
<div class="card">Unrealized<br><b id="unreal">-</b></div>
<div class="card">Drawdown<br><b id="dd">-</b></div>
<div class="card">System Halt<br><b id="halt">-</b></div>
</div>
<div class="layout">
<div class="left">
<div class="card"><h3>Watchlist</h3><div id="watch"></div></div>
<div class="card"><h3>Controls</h3>
<div style="display:flex;gap:6px;flex-wrap:wrap;">
<button onclick="post('/control/halt')">HALT</button>
<button onclick="post('/control/resume')">RESUME</button>
<button onclick="post('/control/flatten')">FLATTEN</button>
</div></div>
<div class="card"><h3>Recent Fills</h3><div id="fills"></div></div>
</div>
<div class="center">
<div class="card"><h3 id="title">Chart</h3><svg id="chart" viewBox="0 0 1000 360"></svg></div>
<div class="grid2">
<div class="card"><h3>Scores</h3><div id="scores"></div></div>
<div class="card"><h3>Reasons / Risk Checks</h3><div id="reasons"></div></div>
</div>
<div class="card"><h3>Logs</h3><div class="logs" id="logs"></div></div>
</div>
<div class="right">
<div class="card"><h3>Open Positions</h3><div id="pos"></div></div>
<div class="card"><h3>Scanner (Top Prediction)</h3><div id="scan"></div></div>
<div class="card"><h3>Backtest</h3>
<div style="display:flex;gap:6px;">
<input id="btSym" value="SPY" style="flex:1;background:#0b1530;color:#dce7ff;border:1px solid #2a3c63;border-radius:6px;padding:6px;">
<button onclick="runBT()">Run</button>
</div>
<pre id="btOut" style="white-space:pre-wrap;"></pre>
</div>
</div>
</div>
<script>
let selected="SPY",cache={symbols:[],system:null,positions:[],logs:[]},ws;
function confColor(v){if(v<0.4)return"#dc2626";if(v<0.68)return"#f59e0b";return"#16a34a"}
async function post(p){await fetch(p,{method:'POST'})}
async function runBT(){const s=document.getElementById('btSym').value.trim().toUpperCase();
const r=await fetch('/backtest/'+s);const j=await r.json();document.getElementById('btOut').textContent=JSON.stringify(j,null,2)}
function renderTop(system){
document.getElementById('eq').textContent=system.equity.toFixed(2);
document.getElementById('cash').textContent=system.cash.toFixed(2);
document.getElementById('real').textContent=system.realized.toFixed(2);
document.getElementById('unreal').textContent=system.unrealized.toFixed(2);
document.getElementById('dd').textContent=system.drawdown_pct.toFixed(3)+'%';
document.getElementById('halt').innerHTML=system.breakers.system_halt?'<span class="pill bad">HALTED</span>':'<span class="pill ok">ACTIVE</span>'}
function renderWatch(symbols){const el=document.getElementById('watch');el.innerHTML='';
symbols.sort((a,b)=>b.scores.prediction-a.scores.prediction);
for(const s of symbols){const d=document.createElement('div');d.className='sym'+(s.symbol===selected?' active':'');
d.onclick=()=>{selected=s.symbol;renderAll()};
d.innerHTML='<div style="display:flex;justify-content:space-between"><b>'+s.symbol+'</b><span>'+s.price.toFixed(2)+'</span></div>'+
'<div class="bar"><div class="fill" style="width:'+Math.round(s.scores.confidence*100)+'%;background:'+confColor(s.scores.confidence)+'"></div></div>'+
'<small>'+s.regime+' | '+s.pattern_label+' | conf '+s.scores.confidence.toFixed(4)+'</small>';el.appendChild(d)}}
function renderScores(s){document.getElementById('scores').innerHTML=
'<table><tr><th>Prediction</th><td>'+s.scores.prediction.toFixed(4)+'</td></tr>'+
'<tr><th>Confidence</th><td>'+s.scores.confidence.toFixed(4)+'</td></tr>'+
'<tr><th>Structure</th><td>'+s.scores.structure.toFixed(4)+'</td></tr>'+
'<tr><th>Momentum</th><td>'+s.scores.momentum.toFixed(4)+'</td></tr>'+
'<tr><th>Volatility</th><td>'+s.scores.volatility.toFixed(4)+'</td></tr>'+
'<tr><th>Flow</th><td>'+s.scores.flow.toFixed(4)+'</td></tr>'+
'<tr><th>News</th><td>'+s.scores.news.toFixed(4)+'</td></tr>'+
'<tr><th>Regime</th><td>'+s.scores.regime.toFixed(4)+'</td></tr>'+
'<tr><th>Agree Count</th><td>'+s.scores.agree_count+'/5</td></tr>'+
'<tr><th>Can Trade</th><td>'+s.can_trade+'</td></tr></table>'}
function renderReasons(s){const rc=(s.reasons||[]).map(x=>'<li>'+x+'</li>').join('');
const rk=Object.entries(s.risk_checks||{}).map(([k,v])=>'<li>'+k+': <b style="color:'+(v?'#86efac':'#fca5a5')+'">'+v+'</b></li>').join('');
document.getElementById('reasons').innerHTML='<b>Reason Codes</b><ul>'+(rc||'<li>none</li>')+'</ul><b>Risk Checks</b><ul>'+rk+'</ul>'}
function renderPositions(positions){const el=document.getElementById('pos');
if(!positions.length){el.innerHTML='<i>No open positions</i>';return}
let html='<table><tr><th>Sym</th><th>Qty</th><th>Avg</th><th>Mark</th><th>UPL</th><th>TS</th></tr>';
for(const p of positions){html+='<tr><td>'+p.symbol+'</td><td>'+p.qty+'</td><td>'+p.avg_price.toFixed(2)+'</td><td>'+p.mark.toFixed(2)+'</td><td>'+p.upl.toFixed(2)+'</td><td>'+p.trailing_stop.toFixed(2)+'</td></tr>'}
html+='</table>';el.innerHTML=html}
function renderFills(fills){let html='<table><tr><th>Side</th><th>Sym</th><th>Qty</th><th>Px</th><th>Reason</th></tr>';
for(const f of (fills||[]).slice().reverse().slice(0,12)){html+='<tr><td>'+f.side+'</td><td>'+f.symbol+'</td><td>'+f.qty+'</td><td>'+f.fill_price.toFixed(2)+'</td><td>'+f.reason+'</td></tr>'}
html+='</table>';document.getElementById('fills').innerHTML=html}
function renderScanner(symbols){const el=document.getElementById('scan');
const top=[...symbols].sort((a,b)=>b.scores.prediction-a.scores.prediction).slice(0,8);
let html='<table><tr><th>Sym</th><th>Score</th><th>Regime</th><th>Pattern</th></tr>';
for(const s of top){html+='<tr><td>'+s.symbol+'</td><td>'+s.scores.prediction.toFixed(4)+'</td><td>'+s.regime+'</td><td>'+s.pattern_label+'</td></tr>'}
html+='</table>';el.innerHTML=html}
function renderLogs(logs){document.getElementById('logs').innerHTML=logs.slice().reverse().slice(0,120).map(x=>'['+x.ts+'] '+x.level+' '+x.msg+' '+JSON.stringify(x.meta)).join('<br>')}
async function drawChart(symbol){const res=await fetch('/candles/'+symbol+'/1m?limit=220');const j=await res.json();
const c=j.candles||[];const svg=document.getElementById('chart');while(svg.firstChild)svg.removeChild(svg.firstChild);
if(!c.length)return;const W=1000,H=360,P=28;const highs=c.map(x=>x.h),lows=c.map(x=>x.l);
const maxP=Math.max(...highs),minP=Math.min(...lows);const xStep=(W-2*P)/c.length;
const y=p=>P+(maxP-p)*((H-2*P)/(maxP-minP+1e-9));
const bg=document.createElementNS('http://www.w3.org/2000/svg','rect');
bg.setAttribute('x',0);bg.setAttribute('y',0);bg.setAttribute('width',W);bg.setAttribute('height',H);bg.setAttribute('fill','#091022');svg.appendChild(bg);
for(let i=0;i<c.length;i++){const bar=c[i];const x=P+i*xStep;const up=bar.c>=bar.o;
const wick=document.createElementNS('http://www.w3.org/2000/svg','line');
wick.setAttribute('x1',x);wick.setAttribute('x2',x);wick.setAttribute('y1',y(bar.h));wick.setAttribute('y2',y(bar.l));
wick.setAttribute('stroke',up?'#22c55e':'#ef4444');svg.appendChild(wick);
const body=document.createElementNS('http://www.w3.org/2000/svg','rect');
body.setAttribute('x',x-1.7);body.setAttribute('y',Math.min(y(bar.o),y(bar.c)));body.setAttribute('width',3.4);
body.setAttribute('height',Math.max(1,Math.abs(y(bar.o)-y(bar.c))));body.setAttribute('fill',up?'#22c55e':'#ef4444');svg.appendChild(body)}}
function renderAll(){if(!cache.system)return;renderTop(cache.system);renderWatch(cache.symbols);renderPositions(cache.positions);
renderFills(cache.fills||[]);renderScanner(cache.symbols);renderLogs(cache.logs);
const s=cache.symbols.find(x=>x.symbol===selected)||cache.symbols[0];
if(s){document.getElementById('title').textContent='Chart: '+s.symbol+' ('+s.regime+', '+s.pattern_label+')';
renderScores(s);renderReasons(s);drawChart(s.symbol)}}
function connect(){ws=new WebSocket('ws://'+location.host+'/ws');
ws.onopen=()=>setInterval(()=>{try{ws.send('ping')}catch(e){}},1000);
ws.onmessage=ev=>{const m=JSON.parse(ev.data);cache.system=m.system;cache.symbols=m.symbols;cache.positions=m.positions;
cache.fills=m.fills;cache.logs=m.logs;
if(!cache.symbols.find(x=>x.symbol===selected)&&cache.symbols.length)selected=cache.symbols[0].symbol;renderAll()};
ws.onclose=()=>setTimeout(connect,1000)}
connect();
</script>
</body></html>"""


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return DASH


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT)
