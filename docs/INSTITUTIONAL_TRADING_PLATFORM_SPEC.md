# Institutional Predictive Trading Analyst Platform

**Version:** 2.1 (agent-executable, paper-trading / research only)  
**Status:** Target architecture and contracts; incremental implementation against this repo.

---

## Relationship to this repository

| Area | Today (`ai_stock_investor`) | This spec |
|------|-----------------------------|-----------|
| UI | Streamlit dashboard | React/TS or retained Streamlit with stricter contracts |
| Data | Yahoo Finance, RSS-style news | Multi-source L1/L2, options, filings (phased) |
| Signals | Heuristic ensemble + `brain_config.json` | Calibrated ML ensemble + explicit risk gates |
| Execution | Paper portfolio in-process | Paper executor service with fill/slippage model |
| Audit | CSV logs, session state | Immutable audit stream + DB provenance |

New work should move toward the contracts below without breaking the paper-only default.

**TrendSpider-style scoring and modules:** see `docs/TRENDSPIDER_STYLE_BLUEPRINT.md`. Optional single-file demo: `trendspider_style_ai_platform.py` (synthetic data, FastAPI).

---

## 0. Mission and hard constraints

Build a **paper-trading research platform** that:

1. Ingests multi-source market, news, options, and filings data (phased).
2. Runs institutional-style feature pipelines.
3. Runs ensemble inference (proxies first, trained models later).
4. Produces analyst-grade trade hypotheses with confidence and evidence.
5. Applies **deterministic** risk gates before any simulated execution.
6. Logs every decision with full provenance.
7. Supports self-calibration via replay, backtest, and retrain workflows.

**Forbidden**

- Autonomous live brokerage execution.
- LLM or model output executing orders without an approved `risk.verdict`.
- Silent failover or hidden model weights.

**Default mode:** `paper` locked unless an explicit operator override (documented, audited).

---

## 1. Definition of done (operational targets)

The platform meets “done” for a release candidate when:

| Criterion | Target |
|-----------|--------|
| Reliability | 99.9% uptime in 24h soak (paper mode, defined test harness) |
| Latency | p95 signal → risk verdict ≤ 150ms at 200 symbols (or documented degradation) |
| Traceability | Every order links to `features`, `model_outputs`, `risk_checks`, `reason_codes` |
| Safety | Global halt blocks new entries ≤ 50ms |
| Calibration | Confidence bucket error ≤ 7% for ≥ 2 of 3 buckets after replay |
| Reproducibility | Same replay seed → same decisions (except configured slippage RNG) |

---

## 2. Architecture

### 2.1 Service graph (canonical names)

Implement as separate processes/containers when scaling; may start as monolith modules with the same boundaries.

| # | Service | Responsibility |
|---|---------|----------------|
| 1 | `svc_ingest_l1` | L1 ticks, staleness, failover |
| 2 | `svc_ingest_l2` | Order book snapshots, skew, iceberg heuristics |
| 3 | `svc_ingest_options` | Options flow, sweeps, GEX inputs |
| 4 | `svc_ingest_news` | Headlines, articles, NLP pipeline |
| 5 | `svc_ingest_sec` | Filings, structured parsing |
| 6 | `svc_feature_engine` | Feature snapshots, quality metadata |
| 7 | `svc_model_inference` | XGB, LSTM, Kalman, HMM, LLM analyst (non-executing) |
| 8 | `svc_ensemble_decider` | Deterministic score aggregation |
| 9 | `svc_risk_guard` | Pre-trade gates, breakers, sizing |
| 10 | `svc_paper_executor` | Limits, repricing, slippage model |
| 11 | `svc_portfolio_ledger` | Positions, PnL, reconciliation |
| 12 | `svc_monitoring_alerts` | Metrics, alerts, heartbeats |

Optional control plane: `dashboard_api_service`, `scheduler_retraining_service`, `backtest_replay_service`.

**Infrastructure (target)**

- Redis: Pub/Sub + optional Streams for replay.
- Postgres with TimescaleDB extension for time-series hypertables.
- Object store or local Parquet fail buffer for DB outage.
- FastAPI gateway + WebSocket; dashboard as React/TS or equivalent.

### 2.2 Latency budget (paper mode, design targets)

| Stage | p95 target |
|-------|------------|
| Tick normalization | ≤ 20ms |
| Feature update | ≤ 40ms |
| Ensemble inference | ≤ 35ms |
| Risk gate | ≤ 10ms |
| Paper order placement | ≤ 15ms |
| End-to-end signal → decision | ≤ 120ms (aligned with §1) |

---

## 3. Event bus contracts

Every event uses a strict envelope:

```json
{
  "event_id": "uuidv7",
  "event_type": "string",
  "ts_ns": 1735689600000000000,
  "source": "svc_name",
  "symbol": "NVDA",
  "correlation_id": "uuidv7",
  "schema_version": "1.0.0",
  "payload": {}
}
```

**Topics (minimum)**

- `raw.l1`, `raw.l2`, `raw.options`, `raw.news`, `raw.sec`
- `feat.snapshot`
- `model.output`
- `decision.intent`
- `risk.verdict`
- `exec.order_intent`, `exec.fill`
- `portfolio.update`
- `alerts.event`
- `audit.log`

Canonical channel aliases (same semantics): `ticks.l1`, `book.l2`, `options.flow`, `news.headline`, `decision.signal`, `order.intent`, `breaker.triggered`, etc. Map to one registry in code.

---

## 4. Storage model (Timescale-oriented)

**Hypertables (conceptual; exact DDL in migrations)**

- `ticks_l1(symbol, ts, price, bid, ask, bid_size, ask_size, trade_size, venue)`
- `book_l2(symbol, ts, bids_jsonb, asks_jsonb)`
- `options_flow(symbol, ts, strike, expiry, cp, premium, delta, gamma, oi, side_tag, sweep)`
- `news_items(symbol, ts, source, headline, body, sentiment, novelty, category, impact_score)`
- `sec_filings(symbol, ts, form_type, parsed_jsonb, signal_strength)`
- `features(symbol, ts, feature_set_version, vector_jsonb, quality_jsonb)`
- `model_outputs(symbol, ts, outputs_jsonb)`
- `decisions(symbol, ts, decision_jsonb, risk_jsonb, approved bool)`
- `orders(ts, order_id, symbol, side, qty, limit_px, fill_px, status, reason_codes text[])`
- `positions(ts, symbol, qty, avg_px, unrealized, realized)`
- `strategy_perf(day, strategy, trades, win_rate, sharpe, max_dd, expectancy)`
- `calibration(day, bucket, predicted_mean, realized_rate, error)`

**Indexes**

- `(symbol, ts DESC)` on all symbol-series tables.
- GIN on JSONB where querying features or model outputs.

**Retention (policy)**

- Raw ticks: 30d hot, 365d cold (or Parquet archive).
- 1m bars / materializations: up to 5y as capacity allows.

**Redis (hot path)**

- Circular tick buffers per symbol (e.g. 48h).
- Latest feature snapshots, risk state, execution health.

**Failover**

- On DB outage: append Parquet chunks locally; reconciliation daemon replays ordered by `ts_ns`; alert on backlog threshold.

---

## 5. Feature library (production definitions)

### 5.1 Volatility

- Parkinson HV windows: 5, 10, 21, 63 bars:  
  `sigma_p = sqrt((1/(4*n*ln(2))) * sum((ln(Hi/Li))^2))`
- ATR windows: 14, 21.
- Vol regime shift: `hv_5 / max(hv_63, eps) >= 1.5` → short-term explosive flag.

### 5.2 Options

- IV rank, IV percentile (52w).
- IV skew: `IV_put_25d / max(IV_call_25d, eps)`.
- Expected move: `atm_straddle / spot` (document ATM horizon).
- GEX per contract: `gamma * OI * spot * 100 / 1e6`; net GEX; zero-gamma level (spline/interpolation); flip zones.

### 5.3 Flow and liquidity

- Weighted mid: `(ask*bid_sz + bid*ask_sz)/(bid_sz+ask_sz+eps)`.
- Cumulative delta windows: 1m, 5m, 30m; divergence vs price (e.g. absorption patterns).
- Order book skew top 10 levels.
- Dark pool ratio (e.g. 20m window).
- Block sequence: ≥ 3 prints above $1M in 60s (non-deteriorating price).

### 5.4 NLP / news

- FinBERT sentiment in [-1, 1].
- Keyword contextual multipliers (examples: FDA approval, investigation, CEO change, beats/misses — tune in config, not magic constants in code paths).
- Novelty: TF-IDF cosine vs rolling 24h corpus.
- Mention velocity: `mentions_60s / max(mentions_60m_avg, eps)`.
- Spillover graph: related tickers (supplier/customer/competitor) when data allows.

### 5.5 Quality

- Feed staleness (ms).
- Provider mode: `primary | secondary | degraded`.
- Missingness ratios.
- Confidence decay since signal start.

---

## 6. Model layer (interfaces)

Python-style contract (serializes to `model.output` payload):

```python
class ModelOutput(TypedDict, total=False):
    xgb_prob_up_5m: float
    lstm_prob_move_15m: float  # P(|return_15m| >= 1%) or equivalent
    kalman_boundary_score: float
    hmm_probs: dict  # e.g. trend / mr / chop
    news_sent_score: float
    llm_override: dict  # stance, confidence, rationale — never directly executable
```

**Models**

| Model | Role | Notes |
|-------|------|--------|
| XGBoost | Binary 5m direction; isotonic calibration | Abstain zone [0.48, 0.52] → NO_EDGE |
| LSTM | Sequence risk (e.g. 60 min @ 10s cadence) | Train/validation windows in training pipeline |
| Kalman | Fair value + trend; boundary score + bands | |
| HMM | Regime probabilities | Observations: e.g. VIX, cross-asset corr, ATR pct |
| LLM analyst | Category-1 events only | JSON only; can set HALT/CAUTION; no direct execution |

---

## 7. Ensemble logic (deterministic)

Base weights (renormalize after regime adjustment):

`score = 0.25*xgb + 0.15*lstm + 0.20*kalman + 0.25*hmm_align + 0.15*news`

**Regime override** (example; configurable):

- If chop: `xgb_weight *= 0.5`, `kalman_weight *= 2.0`, then renormalize.

**Entry candidate** (all required):

1. `score > 0.68`
2. `agree_count >= 3` (of the five model families, defined precisely in code)
3. If LLM triggered: stance not `HALT` / `CAUTION`
4. SPY 5m return > -1% (risk-on guard)

---

## 8. Risk engine (12-point pre-trade gate)

Log each check with pass/fail and reason code.

1. Session status (pre/post rules as configured).
2. Symbol halt status.
3. Portfolio heat (e.g. delta-equivalent cap).
4. Cross-position correlation (haircut if above threshold).
5. Spread threshold by price bucket.
6. Liquidity (e.g. 1m average volume floor).
7. Macro blackout (CPI/FOMC/NFP windows).
8. Earnings blackout (e.g. 48h) unless strategy tag exempts.
9. Time-of-day sizing profile.
10. Friday after 15:00 ET: no new entries (configurable).
11. PDT / day-trade policy simulation.
12. Executor health: ping latency ≤ 200ms.

**Sizing**

- Quarter Kelly cap 0.25; position cap 10% equity; VIX > 30 haircut 33%; correlation haircut 50% when applicable.

**Circuit breakers**

- Symbol: e.g. 5% in 2m without news → pause symbol.
- Portfolio: daily -2% → no new entries; -4% → flatten.
- System: SPY -2% in 5m → freeze new entries 30m (DEFCON).

**Kill switch**

- `POST /control/halt_all` sets global halt; must take effect ≤ 50ms in process.

---

## 9. Execution (paper, realistic)

**Entry**

- Post limit at bid; adaptive repricing (e.g. every 5s); cancel if adverse move > 0.15%; chase only if confirm > 0.3%.

**Exit**

- TP limit; reversal detector near TP; trailing stop `2 * ATR(5m)` ratchet; time stop 45m if PnL in dead-money band ±0.2%.

**Slippage**

- Function of spread, volatility, participation, queue-depth proxy.

**Fees**

- Configurable per-share + regulatory approximations.

---

## 10. Dashboard (minimum contract)

**Top:** Feed health LEDs, provider mode, ingest lag, regime.

**Left:** Watchlist with confidence bars; scanners (GEX, options flow, dark pool, insider clusters).

**Center:** Candles; overlays (VWAP, AVWAP, Kalman bands, zero-gamma); subpanels (cum delta, rel vol, sentiment); optional prediction cone.

**Right:** Positions, pending orders, risk gauges, LLM commentary (read-only).

**Bottom:** Millisecond audit log; HALT / FLATTEN; replay sandbox.

**WebSocket tick (≥ 1 Hz):** system state, symbols, positions, orders, alerts.

---

## 11. Observability and SRE

**Metrics:** throughput by topic, p50/p95/p99 latency, feature freshness, confidence distribution, reject histogram, slippage, breaker activations.

**Tracing:** OpenTelemetry per `correlation_id`.

**Alerts:** TRADE_EXECUTED, STOP_LOSS_HIT, ANOMALY_DETECTED, DAILY_SUMMARY (e.g. 16:15 ET).

**Runbooks:** provider failover, DB outage/replay, stuck queue, model timeout.

**Structured log:** `ts`, `level`, `service`, `symbol`, `correlation_id`, `event`, `details`.

---

## 12. Backtest, replay, calibration

**Nightly:** Replay prior day (e.g. 10x); randomized slippage seed; calibration buckets 0.60–0.70, 0.70–0.80, 0.80–1.00.

**Retrain trigger:** |bucket_error| > 5% for 3 consecutive days (configurable).

**Weekly:** XGB on 180d 1m; LSTM on 90d 10s; Bayesian HPO budget; promote only on walk-forward Sharpe and max drawdown constraints.

**Strategy decay:** Disable if 30d Sharpe < 0.5 for 20 sessions.

---

## 13. Security and governance

- API auth: JWT + RBAC (`viewer`, `analyst`, `operator`); writes require `operator`.
- Immutable audit stream.
- Model and feature version pinning + checksum.
- Config changes: signed change record or versioned PR for production.

---

## 14. Control-plane API (minimum)

| Method | Path |
|--------|------|
| GET | `/health`, `/status`, `/symbols` |
| GET | `/symbol/{ticker}/snapshot`, `/features`, `/models` |
| GET | `/portfolio`, `/orders?state=...`, `/logs?...` |
| POST | `/control/halt_all`, `/flatten_all`, `/resume` |
| POST | `/backtest/run` |
| GET | `/backtest/{run_id}`, `/metrics/calibration`, `/metrics/strategies` |

---

## 15. Implementation priority (build order)

1. Bootstrap repo layout + infra contracts (Redis, DB, gateway).
2. Event envelope + topic registry + tests.
3. Ingest stubs + failover hooks.
4. Feature engine + unit tests for every formula.
5. Model interfaces + proxy inference.
6. Ensemble + deterministic rules.
7. Risk gate + breakers + kill switch.
8. Paper executor + ledger + PnL.
9. Dashboard + WebSocket.
10. Replay/backtest + calibration reports.
11. Retraining scheduler + promotion policy.
12. Observability, runbooks, soak and chaos tests.

---

## 16. Test matrix

**Unit:** Feature formulas, score aggregation, risk branches, breaker conditions.

**Integration:** Tick → decision → risk → paper fill; failover ordering; DB fallback + replay correctness.

**Load:** e.g. 500 symbols simulated; p95 latency retained or documented degradation.

**Chaos:** Kill provider, stall DB, model timeout, queue burst.

**Compliance:** No execution when halt active; no execution from LLM-only signal.

---

## 17. Non-negotiables

- No order without approved `risk.verdict` and healthy executor.
- No hidden model weights; serialized artifacts versioned.
- No silent failover; must alert.
- No stale features for execution (> 2s) unless explicit degraded mode and logged.
- No missing audit trail fields for decisions and fills.

---

## 18. Next artifacts (for zero-ambiguity implementation)

- `openapi.yaml` for control plane.
- `event_schema.json` (JSON Schema per `event_type`).
- `db_migrations.sql` for Timescale hypertables.
- `acceptance_tests.feature` or equivalent executable Gherkin.

---

*End of specification.*
