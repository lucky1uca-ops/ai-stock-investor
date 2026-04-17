# TrendSpider-style (and improved) blueprint

Paper / research only. No autonomous live order routing. Complements `INSTITUTIONAL_TRADING_PLATFORM_SPEC.md`.

---

## 1) What to emulate

- Automated trendline detection  
- Pattern recognition (triangles, channels, wedges, H&S)  
- Multi-timeframe confluence  
- Dynamic alerts  
- Strategy tester + scanner  

---

## 2) What to add to outperform (legitimately)

- Probabilistic scoring (not binary signals)  
- Regime-aware model weights  
- News + filings + options flow fusion  
- Confidence calibration + drift detection  
- Explainability panel (“why signal fired”)  

---

## 3) Core prediction formula (practical)

For each symbol / timeframe:

```text
PredictionScore =
  0.30*Structure
+ 0.20*Momentum
+ 0.15*Volatility
+ 0.15*Flow
+ 0.10*News
+ 0.10*Regime
```

Where:

| Term | Meaning |
|------|--------|
| **Structure** | Trendline quality + breakout quality + support/resistance distance |
| **Momentum** | RSI slope, MACD histogram slope, ADX trend strength |
| **Volatility** | ATR expansion + HV/IV context |
| **Flow** | Cum delta + unusual options proxy + dark-pool proxy |
| **News** | Sentiment × novelty × relevance |
| **Regime** | Trend / chop / mean-revert probability |

**Trigger long candidate**

- Score > 0.68  
- Multi-timeframe agreement (e.g. 5m + 15m + 1h aligned)  
- No risk gate violations  

---

## 4) Must-have modules (single system)

| Module | Role |
|--------|------|
| **AutoTrend Engine** | Swing points (zigzag/fractal), RANSAC trendlines, touch count + cleanliness, breakout validation vs volume/ATR |
| **Pattern Engine** | Triangles, wedge, channel, flag; confidence from geometry fit + breakout direction probability |
| **MTF Confluence Engine** | Signals on 1m / 5m / 15m / 1h; higher TFs weighted more in trend regime |
| **Signal Quality Engine** | Penalize chop; penalize wide spreads / low liquidity; calibrated confidence [0, 1] |
| **Analyst AI Layer** | Thesis, invalidation, key levels, risk factors — **never executes** |
| **Backtest + Calibration** | Walk-forward only; bucket reliability; auto-disable decayed strategies |

---

## 5) TrendSpider-like scanner query examples

- “Bullish triangle breakout + volume > 2× + 15m/1h trend aligned”  
- “Price reclaim AVWAP + positive cumulative delta divergence + neutral-to-positive news”  
- “Approaching zero-gamma zone with breakout probability > 0.7”  

---

## 6) Better-than-basic alerting

Alert payload should include:

- Symbol, timeframe, setup type  
- Score, confidence, agreement count  
- Key levels (entry / invalidation / target bands)  
- Reason codes (top five contributors)  
- Snapshot link for visual verification  

---

## 7) Safety and realism

- Paper execution by default  
- Strict risk caps  
- Kill switch  
- No autonomous live order routing  

---

## 8) Reference implementation

A **single-file demo** (synthetic market, FastAPI + WebSocket + embedded UI) lives at:

`../trendspider_style_ai_platform.py`

Run:

```bash
pip install fastapi "uvicorn[standard]" numpy pandas
python trendspider_style_ai_platform.py
```

Open `http://127.0.0.1:8010`. This is a **simulation harness** for the scoring/risk/paper loop — not production data.
