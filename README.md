# Predictive Paradox — Summary Report
**IITG.ai Recruitment Task | Electricity Demand Forecasting**
**Model: LightGBM | Train: 2015–2023 | Test: 2024 (strict hold-out)**

---

## ✅ Final Results

| Metric | Value |
|--------|-------|
| **MAPE (Primary)** | **2.3372%** |
| MAE | 264.93 MW |
| RMSE | 378.81 MW |
| R² | 0.9760 |
| Training rows | 75,538 (Apr 2015 – Dec 2023) |
| Test rows | 8,784 (all of 2024) |
| Features | 80 |
| Best iteration | 1,685 (early stopping) |

> **Interpretation**: A MAPE of **~2.3%** means the model's average error is only 2.3% of actual demand. For national grid forecasting, anything under 5% is considered production-ready. This model explains **97.6% of variance** in 2024 hourly demand.

---

## 1. Data Preparation & Structural Integrity

### 1A. Half-Hourly Timestamps (xx:30 entries)
**Problem**: 4,181 rows had timestamps ending in :30 (e.g., 17:30, 18:30), creating a non-uniform time axis that cannot be used directly in an hourly model.

**Resolution** (per specification):
- Floored each xx:30 timestamp to its parent hour (18:30 → 18:00)
- Combined with the existing xx:00 row by taking an **equal-weight average** (0.5 × hourly + 0.5 × half-hourly)
- Rationale: both readings are valid measurements of the same hourly period; averaging smooths noise while preserving signal

### 1B. Missing Timestamps
**Problem**: After merging to a complete hourly grid, 1,051 timestamps had no data.

**Resolution** (per specification):
- Applied **forward fill** (limit=24h): each missing timestamp inherits the value of the most recent valid previous timestamp
- This is the operationally correct approach — if we don't know demand at t, the best estimate is the last known value
- Remaining gaps after 24h ffill were handled with a short backward fill

### 1C. Anomaly Detection on demand_mw
**Problem**: Raw data had severe spikes (max value: 156,050 MW — physically impossible for Bangladesh's ~14,000 MW grid).

**Two-stage removal**:
1. **Physical bounds** [2,000 MW – 20,000 MW]: Values outside this range are impossible for the Bangladesh PGCB grid. Removed first.
2. **Rolling Z-Score (window=168h, threshold=4σ)**: For each point, computed centred 1-week rolling mean and std. Points with |z| > 4.0 are local spikes anomalous relative to their context window.
3. **Refill**: Anomalous values replaced with forward fill from previous valid values (consistent with the missing-timestamp strategy)

### 1D. Economic Data Integration
**Problem**: Annual data cannot directly join hourly rows.

**Solution**: Pivoted to year-indexed wide format → joined each hourly row to its calendar year's economic values. This is the only logically sound approach: economic conditions change annually, so each hour in 2022 should carry 2022's economic context.

**Selected Indicators** (hypothesis: each drives electricity demand):

| Indicator | Economic Hypothesis |
|-----------|-------------------|
| `gdp_growth_pct` | Higher GDP growth → more industrial activity → more electricity |
| `gdp_per_capita` | Richer population → more appliances, AC, lighting |
| `gdp_total` | Overall economic scale proxy |
| `elec_kwh_per_cap` | Direct measure of historical per-capita electricity use |
| `elec_access_pct` | More people connected → higher baseline demand |
| `urban_pop` / `urban_pop_pct` | Urbanisation drives appliance adoption and industrial load |
| `population` | Raw population size scales total demand |
| `industry_gdp_pct` | Industry is the largest electricity consumer |
| `inflation_pct` | High inflation can reduce discretionary energy use |
| `energy_use_per_cap` | Overall energy intensity of the economy |
| `fossil_fuel_pct` | Energy mix context; fossil-heavy grids track demand differently |
| `renewable_pct` | Rising renewables change supply-side patterns |

---

## 2. Feature Engineering

**Core challenge**: LightGBM treats every row independently — it has no memory. We must encode all temporal structure as explicit columns.

### 2A. Calendar Features (13 features)
| Feature | Why it matters |
|---------|---------------|
| `hour` | The single strongest demand driver — daily load cycle |
| `day_of_week` | Weekday vs weekend patterns differ dramatically |
| `is_weekend`, `is_friday` | Friday is part of Bangladesh's weekend (Fri-Sat); demand drops |
| `month`, `quarter` | Seasonal patterns — pre-monsoon (Mar-May) hottest, highest demand |
| `season` (0–3) | Explicit Winter/Pre-monsoon/Monsoon/Post-monsoon encoding |
| `is_morning_peak` (8-11am) | Bangladesh morning industrial/commercial peak |
| `is_evening_peak` (7-10pm) | Bangladesh evening domestic+lighting peak |
| `day_of_year` | Smooth annual trend |

### 2B. Cyclical Encoding (8 features)
Sin/cos pairs for hour, day-of-week, month, day-of-year.

**Why**: Raw integer encoding (hour 0, 1, … 23) makes hour 23 appear far from hour 0, but they are adjacent. Cyclical encoding wraps the scale so the model correctly learns that 11pm and midnight are close. This is critical for tree-based models which cannot infer periodicity.

### 2C. Lag Features — giving the model a "memory" (10 features)
| Lag | Captures |
|-----|---------|
| 1h, 2h, 3h, 4h | Short-range autocorrelation (demand rarely jumps abruptly) |
| 6h, 12h | Intraday context |
| 24h, 48h | Same hour yesterday / day before — daily repetition |
| 168h | Same hour last week — weekly seasonality |
| 336h | Same hour two weeks ago — medium-term trend |

### 2D. Rolling Aggregate Features (14 features)
All computed on `demand_mw.shift(1)` (no leakage from current hour):
- **Rolling means** (6h, 12h, 24h, 48h, 168h): Recent demand trend
- **Rolling std** (24h, 168h): Volatility context
- **Rolling max/min** (24h, 168h): Range-based features

### 2E. Derived Demand Features (3 features)
- `diff_1h`: Hour-over-hour change (momentum) — top-ranked feature
- `diff_24h`: Today vs yesterday same hour (daily change pattern)
- `demand_rel`: Current demand / 24h rolling mean (normalised position within daily cycle)

### 2F. Weather Features (10 features)
- `cooling_deg`: max(0, temp − 24°C) — directly models AC load from heat
- `discomfort`: Humidex-style comfort index — better than raw temperature for human thermal load
- `cool_x_peak`: cooling_degree × evening_peak — hot evenings drive AC and lighting simultaneously
- Temperature and humidity lags (24h, 168h) and rolling means

### 2G. Grid/Supply Features (4 features)
Lagged (t−1) gas, coal, and India HVDC import levels. The fuel mix correlates with demand — high gas generation signals high industrial load. All lagged to avoid leakage.

---

## 3. Validation Strategy

**No data leakage**: All features computed exclusively from timestamps ≤ t. The target is demand at t+1. The model never sees any 2024 data during training.

**Chronological split**:
- Train: 2015-04-26 → 2023-12-31 (75,538 rows)
- Test: 2024-01-01 → 2024-12-31 (8,784 rows)

**Early stopping**: Used Nov–Dec 2023 as a validation window to find the optimal number of trees (1,685), then retrained on the full training set.

---

## 4. Feature Importance Insights

**Category breakdown**:

| Category | Total Importance | Share |
|----------|-----------------|-------|
| Demand Lags | 24,167 | 25.1% |
| Weather | 17,274 | 17.9% |
| Calendar | 16,704 | 17.3% |
| Rolling Stats | 15,559 | 16.1% |
| Demand Deltas | 9,978 | 10.4% |
| Grid/Supply | 9,612 | 10.0% |
| Economic | 1,534 | 1.6% |
| Cyclical | 1,052 | 1.1% |

**Key insights**:
1. **Demand delta features (`diff_1h`, `diff_24h`) are ranked #1 and #2** — the rate of change matters more than the level itself. This makes physical sense: the grid operator cares most about how fast demand is rising or falling.
2. **Hour of day is #4** — the daily load cycle is the dominant structural pattern.
3. **Weather (cooling, humidity, temperature) accounts for 18%** of importance — Bangladesh's tropical heat makes AC load a major driver.
4. **Grid/Supply features (gas_l1, coal_l1, india_bheramara_hvdc_l1) account for 10%** — the previous hour's generation mix is a strong proxy for the current demand regime.
5. **Economic indicators have lower individual importance (1.6%)** — this is expected: annual indicators change slowly and primarily shift the baseline level across years, which lags and rolling means already partially capture. Their value is in modelling multi-year demand growth.

---

*Model: LightGBM with L1 objective (robust to remaining outliers) | MAPE = 2.34% on 2024 hold-out*
