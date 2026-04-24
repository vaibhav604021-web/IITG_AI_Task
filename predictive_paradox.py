
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')   # saves plots as files (no display needed)
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')
import os

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import lightgbm as lgb

SEED = 42
np.random.seed(SEED)

# ----------------------------------------------------------------
# STEP 1 — LOAD DATA
# ----------------------------------------------------------------
print("\n" + "="*55)
print("  STEP 1: Loading datasets...")
print("="*55)

pgcb     = pd.read_excel('PGCB_date_power_demand.xlsx')
weather  = pd.read_excel('weather_data.xlsx', header=3)
econ_raw = pd.read_csv('economic_full_1.csv')

print(f"  PGCB     : {pgcb.shape}")
print(f"  Weather  : {weather.shape}")
print(f"  Economic : {econ_raw.shape}")

# ----------------------------------------------------------------
# STEP 2 — PGCB CLEANING
# ----------------------------------------------------------------
print("\n" + "="*55)
print("  STEP 2: Cleaning PGCB demand data...")
print("="*55)

num_cols = ['generation_mw','demand_mw','load_shedding','gas','liquid_fuel',
            'coal','hydro','solar','wind','india_bheramara_hvdc',
            'india_tripura','india_adani','nepal']

pgcb['datetime'] = pd.to_datetime(pgcb['datetime'])
for c in num_cols:
    pgcb[c] = pd.to_numeric(pgcb[c], errors='coerce')
pgcb = pgcb.sort_values('datetime').reset_index(drop=True)

# Clarification 1: merge xx:30 into xx:00 by equal-weight average
mask_30  = pgcb['datetime'].dt.minute == 30
pgcb_30  = pgcb[mask_30].copy()
pgcb_30['datetime'] = pgcb_30['datetime'].dt.floor('h')   # 18:30 → 18:00
combined = pd.concat([pgcb[~mask_30], pgcb_30]).sort_values('datetime').reset_index(drop=True)
df = combined.groupby('datetime')[num_cols].mean().reset_index()
print(f"  After xx:30 merge    : {len(df)} unique hourly rows")

# Clarification 2: fill missing timestamps with previous values (ffill)
full_idx = pd.date_range(df['datetime'].min(), df['datetime'].max(), freq='h')
df = df.set_index('datetime').reindex(full_idx)
df.index.name = 'datetime'
print(f"  Missing timestamps   : {df['demand_mw'].isna().sum()}")
df = df.ffill(limit=24).bfill(limit=24).reset_index()
print(f"  NaN after ffill      : {df['demand_mw'].isna().sum()}")

# Anomaly removal — physical bounds
df['demand_mw'] = df['demand_mw'].astype(float)
n_phys = ((df['demand_mw'] < 2000) | (df['demand_mw'] > 20000)).sum()
df.loc[(df['demand_mw'] < 2000) | (df['demand_mw'] > 20000), 'demand_mw'] = np.nan
print(f"  Physical outliers    : {n_phys}")

# Anomaly removal — rolling z-score (168h window)
rm = df['demand_mw'].rolling(168, min_periods=24, center=True).mean()
rs = df['demand_mw'].rolling(168, min_periods=24, center=True).std()
n_z = (((df['demand_mw'] - rm).abs() / (rs + 1e-9)) > 4.0).sum()
df.loc[((df['demand_mw'] - rm).abs() / (rs + 1e-9)) > 4.0, 'demand_mw'] = np.nan
print(f"  Z-score outliers     : {n_z}")
df['demand_mw'] = df['demand_mw'].ffill(limit=24).bfill(limit=24)
print(f"  Final NaN demand     : {df['demand_mw'].isna().sum()}")

# Clean generation_mw too
df['generation_mw'] = df['generation_mw'].astype(float)
df.loc[(df['generation_mw'] < 1000) | (df['generation_mw'] > 25000), 'generation_mw'] = np.nan
df['generation_mw'] = df['generation_mw'].ffill(limit=24).bfill(limit=24)

# ----------------------------------------------------------------
# STEP 3 — WEATHER DATA
# ----------------------------------------------------------------
print("\n" + "="*55)
print("  STEP 3: Preparing weather data...")
print("="*55)

weather.rename(columns={'time': 'datetime'}, inplace=True)
weather['datetime'] = pd.to_datetime(weather['datetime'])
weather = weather.sort_values('datetime').drop_duplicates('datetime').reset_index(drop=True)
weather.columns = [
    'datetime', 'temp_c', 'humidity_pct', 'apparent_temp_c', 'precipitation_mm',
    'dew_point_c', 'soil_temp_c', 'wind_dir_deg', 'cloud_cover_pct', 'sunshine_s'
]
for col in ['temp_c', 'humidity_pct', 'precipitation_mm',
            'dew_point_c', 'cloud_cover_pct', 'sunshine_s']:
    weather[col] = weather[col].ffill(limit=6)
print(f"  Weather shape        : {weather.shape}")

# ----------------------------------------------------------------
# STEP 4 — ECONOMIC DATA
# Hypothesis: GDP, electricity access, urbanisation, industry share,
# inflation and energy intensity all drive long-term demand levels.
# ----------------------------------------------------------------
print("\n" + "="*55)
print("  STEP 4: Preparing economic data...")
print("="*55)

relevant_indicators = [
    'GDP growth (annual %)',
    'GDP per capita (current US$)',
    'GDP (current US$)',
    'Electric power consumption (kWh per capita)',
    'Access to electricity (% of population)',
    'Urban population',
    'Urban population (% of total population)',
    'Population, total',
    'Industry (including construction), value added (% of GDP)',
    'Inflation, consumer prices (annual %)',
    'Energy use (kg of oil equivalent per capita)',
    'Fossil fuel energy consumption (% of total)',
    'Renewable energy consumption (% of total final energy consumption)',
]

short_names = {
    'GDP growth (annual %)':                                                   'gdp_growth_pct',
    'GDP per capita (current US$)':                                            'gdp_per_capita',
    'GDP (current US$)':                                                       'gdp_total',
    'Electric power consumption (kWh per capita)':                             'elec_kwh_per_cap',
    'Access to electricity (% of population)':                                 'elec_access_pct',
    'Urban population':                                                        'urban_pop',
    'Urban population (% of total population)':                                'urban_pop_pct',
    'Population, total':                                                       'population',
    'Industry (including construction), value added (% of GDP)':               'industry_gdp_pct',
    'Inflation, consumer prices (annual %)':                                   'inflation_pct',
    'Energy use (kg of oil equivalent per capita)':                            'energy_use_per_cap',
    'Fossil fuel energy consumption (% of total)':                             'fossil_fuel_pct',
    'Renewable energy consumption (% of total final energy consumption)':      'renewable_pct',
}

econ_f   = econ_raw[econ_raw['Indicator Name'].isin(relevant_indicators)].copy()
yr_cols  = [str(y) for y in range(2015, 2026)]
econ_piv = econ_f.set_index('Indicator Name')[yr_cols].T
econ_piv.index = econ_piv.index.astype(int)
econ_piv.index.name = 'year'
econ_piv = econ_piv.reset_index()
econ_piv.rename(columns=short_names, inplace=True)

for col in econ_piv.columns[1:]:
    econ_piv[col] = pd.to_numeric(econ_piv[col], errors='coerce')
econ_piv = econ_piv.sort_values('year')
for col in econ_piv.columns[1:]:
    econ_piv[col] = econ_piv[col].interpolate().ffill().bfill()

print(f"  Economic indicators  : {list(econ_piv.columns[1:])}")

# ----------------------------------------------------------------
# STEP 5 — MERGE
# ----------------------------------------------------------------
print("\n" + "="*55)
print("  STEP 5: Merging datasets...")
print("="*55)

df = df.merge(weather, on='datetime', how='left')
df['year'] = df['datetime'].dt.year
df = df.merge(econ_piv, on='year', how='left')
print(f"  Merged shape         : {df.shape}")

# ----------------------------------------------------------------
# STEP 6 — FEATURE ENGINEERING
# ----------------------------------------------------------------
print("\n" + "="*55)
print("  STEP 6: Engineering features...")
print("="*55)

df = df.sort_values('datetime').reset_index(drop=True)

# Calendar
df['hour']         = df['datetime'].dt.hour
df['day_of_week']  = df['datetime'].dt.dayofweek
df['day_of_month'] = df['datetime'].dt.day
df['month']        = df['datetime'].dt.month
df['quarter']      = df['datetime'].dt.quarter
df['week_of_year'] = df['datetime'].dt.isocalendar().week.astype(int)
df['day_of_year']  = df['datetime'].dt.dayofyear
df['is_weekend']   = (df['day_of_week'] >= 5).astype(int)
df['is_friday']    = (df['day_of_week'] == 4).astype(int)

# Cyclical sin/cos (prevents tree model treating 23h and 0h as far apart)
df['hour_sin']  = np.sin(2 * np.pi * df['hour'] / 24)
df['hour_cos']  = np.cos(2 * np.pi * df['hour'] / 24)
df['dow_sin']   = np.sin(2 * np.pi * df['day_of_week'] / 7)
df['dow_cos']   = np.cos(2 * np.pi * df['day_of_week'] / 7)
df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
df['doy_sin']   = np.sin(2 * np.pi * df['day_of_year'] / 365)
df['doy_cos']   = np.cos(2 * np.pi * df['day_of_year'] / 365)

# Bangladesh-specific peak hours and season
df['is_morning_peak'] = ((df['hour'] >= 8)  & (df['hour'] <= 11)).astype(int)
df['is_evening_peak'] = ((df['hour'] >= 19) & (df['hour'] <= 22)).astype(int)
df['season'] = df['month'].map({
    12: 0, 1: 0, 2: 0,          # Winter
    3: 1, 4: 1, 5: 1,           # Pre-monsoon (hottest)
    6: 2, 7: 2, 8: 2, 9: 2,    # Monsoon
    10: 3, 11: 3                 # Post-monsoon
})

# Lag features (encoding temporal memory for non-sequential model)
for lag in [1, 2, 3, 4, 6, 12, 24, 48, 168, 336]:
    df[f'lag_{lag}h'] = df['demand_mw'].shift(lag)

# Rolling aggregates (all shifted by 1 to avoid target leakage)
ds = df['demand_mw'].shift(1)
for w in [6, 12, 24, 48, 168]:
    df[f'roll_mean_{w}h'] = ds.rolling(w, min_periods=w // 2).mean()
for w in [24, 168]:
    df[f'roll_std_{w}h']  = ds.rolling(w, min_periods=w // 2).std()
    df[f'roll_max_{w}h']  = ds.rolling(w, min_periods=w // 2).max()
    df[f'roll_min_{w}h']  = ds.rolling(w, min_periods=w // 2).min()

# Derived demand features
df['diff_1h']    = df['demand_mw'].shift(1) - df['demand_mw'].shift(2)
df['diff_24h']   = df['demand_mw'].shift(1) - df['demand_mw'].shift(25)
df['demand_rel'] = df['lag_1h'] / (df['roll_mean_24h'] + 1e-9)

# Weather features
df['cooling_deg']    = np.maximum(0, df['temp_c'] - 24.0)
df['heating_deg']    = np.maximum(0, 15.0 - df['temp_c'])
df['discomfort']     = df['temp_c'] - 0.55 * (1 - df['humidity_pct'] / 100) * (df['temp_c'] - 14.5)
df['temp_lag_24h']   = df['temp_c'].shift(24)
df['temp_lag_168h']  = df['temp_c'].shift(168)
df['temp_roll_24h']  = df['temp_c'].shift(1).rolling(24, min_periods=12).mean()
df['humid_roll_24h'] = df['humidity_pct'].shift(1).rolling(24, min_periods=12).mean()
df['cool_x_peak']    = df['cooling_deg'] * df['is_evening_peak']
df['temp_x_peak']    = df['temp_c']      * df['is_evening_peak']
df['rain_flag']      = (df['precipitation_mm'] > 0.5).astype(float)

# Lagged grid/supply features
for col in ['gas', 'coal', 'india_bheramara_hvdc']:
    if col in df.columns:
        df[col] = df[col].fillna(0)
        df[f'{col}_l1'] = df[col].shift(1)
df['loadshed_l1'] = df['load_shedding'].fillna(0).shift(1)

# Target: next hour's demand
df['target'] = df['demand_mw'].shift(-1)

print(f"  Total features built : {df.shape[1]} columns")

# ----------------------------------------------------------------
# STEP 7 — TRAIN / TEST SPLIT
# Train = 2015–2023 | Test = 2024
# ----------------------------------------------------------------
print("\n" + "="*55)
print("  STEP 7: Train/Test split...")
print("="*55)

EXCL = [
    'datetime', 'target', 'demand_mw', 'year',
    'gas', 'liquid_fuel', 'coal', 'hydro', 'solar', 'wind',
    'india_bheramara_hvdc', 'india_tripura', 'india_adani', 'nepal',
    'load_shedding', 'generation_mw'
]

df_m  = df.dropna(subset=['target', 'lag_168h']).copy().reset_index(drop=True)
FEAT  = [c for c in df_m.columns
         if c not in EXCL and df_m[c].dtype in ['float64','int64','int32','float32']]

train_df = df_m[df_m['datetime'] <  '2024-01-01'].copy()
test_df  = df_m[(df_m['datetime'] >= '2024-01-01') &
                (df_m['datetime'] <  '2025-01-01')].copy()

X_train = train_df[FEAT];  y_train = train_df['target']
X_test  = test_df[FEAT];   y_test  = test_df['target']

# Fill NaN with TRAIN medians only (no leakage from test)
train_med = X_train.median()
X_train   = X_train.fillna(train_med)
X_test    = X_test.fillna(train_med)

print(f"  Features             : {len(FEAT)}")
print(f"  Train rows           : {len(X_train):,}  "
      f"({train_df['datetime'].min().date()} → {train_df['datetime'].max().date()})")
print(f"  Test  rows           : {len(X_test):,}  "
      f"({test_df['datetime'].min().date()} → {test_df['datetime'].max().date()})")

# ----------------------------------------------------------------
# STEP 8 — LIGHTGBM TRAINING
# ----------------------------------------------------------------
print("\n" + "="*55)
print("  STEP 8: Training LightGBM model...")
print("="*55)

def mape(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true > 100
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

# Early stopping on Nov–Dec 2023 (last 2 months of training data)
val_cut  = '2023-11-01'
X_tr_sub = X_train[train_df['datetime'] <  val_cut]
y_tr_sub = y_train[train_df['datetime'] <  val_cut]
X_val    = X_train[train_df['datetime'] >= val_cut]
y_val    = y_train[train_df['datetime'] >= val_cut]

lgb_params = {
    'objective':         'regression_l1',  # MAE loss — robust to remaining outliers
    'metric':            'mape',
    'n_estimators':      2000,
    'learning_rate':     0.05,
    'num_leaves':        63,
    'max_depth':         8,
    'min_child_samples': 50,
    'feature_fraction':  0.8,
    'bagging_fraction':  0.8,
    'bagging_freq':      5,
    'lambda_l1':         0.1,
    'lambda_l2':         0.1,
    'random_state':      SEED,
    'n_jobs':            -1,
    'verbose':           -1,
}

print("  Running early stopping to find optimal n_estimators...")
lgb_cv = lgb.LGBMRegressor(**lgb_params)
lgb_cv.fit(
    X_tr_sub, y_tr_sub,
    eval_set=[(X_val, y_val)],
    callbacks=[
        lgb.early_stopping(stopping_rounds=75, verbose=False),
        lgb.log_evaluation(period=200)
    ]
)
best_n = lgb_cv.best_iteration_
print(f"  Best n_estimators    : {best_n}")

# Retrain on the FULL training set with best_n
print("  Retraining on full training data...")
lgb_params['n_estimators'] = best_n
lgb_final = lgb.LGBMRegressor(**lgb_params)
lgb_final.fit(X_train, y_train)

# ----------------------------------------------------------------
# STEP 9 — EVALUATE
# ----------------------------------------------------------------
print("\n" + "="*55)
print("  STEP 9: Evaluating on 2024 test set...")
print("="*55)

preds = lgb_final.predict(X_test)

test_mape = mape(y_test, preds)
test_mae  = mean_absolute_error(y_test, preds)
test_rmse = np.sqrt(mean_squared_error(y_test, preds))
test_r2   = r2_score(y_test, preds)

print(f"\n  {'='*45}")
print(f"  FINAL RESULTS — 2024 Hold-Out Test Set")
print(f"  {'='*45}")
print(f"  MAPE  (primary) : {test_mape:.4f}%")
print(f"  MAE             : {test_mae:.2f} MW")
print(f"  RMSE            : {test_rmse:.2f} MW")
print(f"  R²              : {test_r2:.6f}")
print(f"  {'='*45}\n")

# ----------------------------------------------------------------
# STEP 10 — FEATURE IMPORTANCE
# ----------------------------------------------------------------
print("="*55)
print("  STEP 10: Computing feature importance...")
print("="*55)

imp_df = pd.DataFrame({
    'feature':    FEAT,
    'importance': lgb_final.feature_importances_
}).sort_values('importance', ascending=False).reset_index(drop=True)

print("\n  Top 20 Features:")
for _, r in imp_df.head(20).iterrows():
    print(f"    {r['feature']:<40} {int(r['importance'])}")

# Category analysis
def categorise(f):
    if 'lag_' in f:                                                    return 'Demand Lags'
    if any(x in f for x in ['roll_mean','roll_std','roll_max','roll_min']): return 'Rolling Stats'
    if 'diff_' in f or 'demand_rel' in f:                             return 'Demand Deltas'
    if any(x in f for x in ['temp','humid','cool','heat','disc',
                              'rain','precip','cloud','sunshine']):    return 'Weather'
    if any(x in f for x in ['hour','day_','week','month','quarter',
                              'season','peak','weekend','friday','doy']): return 'Calendar'
    if 'sin' in f or 'cos' in f:                                       return 'Cyclical'
    if any(x in f for x in ['gdp','urban','pop','elec','energy',
                              'industry','inflation','fossil','renew']): return 'Economic'
    if any(x in f for x in ['gas','coal','india','loadshed','wind_dir']): return 'Grid/Supply'
    return 'Other'

imp_df['category'] = imp_df['feature'].apply(categorise)
cat_imp = imp_df.groupby('category')['importance'].sum().sort_values(ascending=False)
print("\n  Importance by category:")
for cat, val in cat_imp.items():
    pct = val / cat_imp.sum() * 100
    print(f"    {cat:<20} {int(val):>7}  ({pct:.1f}%)")

# ----------------------------------------------------------------
# STEP 11 — SAVE PLOTS
# ----------------------------------------------------------------
print("\n" + "="*55)
print("  STEP 11: Saving plots...")
print("="*55)

# Plot 1: Actual vs Predicted
pred_df = test_df[['datetime','month','hour']].copy()
pred_df['actual']    = y_test.values
pred_df['predicted'] = preds
pred_df['pct_error'] = np.abs((pred_df['actual'] - pred_df['predicted'])
                               / pred_df['actual']) * 100

fig, axes = plt.subplots(2, 1, figsize=(16, 9))
td = pred_df['datetime']
axes[0].plot(td, pred_df['actual'],    color='steelblue', lw=0.5, label='Actual',    alpha=0.85)
axes[0].plot(td, pred_df['predicted'], color='orangered', lw=0.5, label='Predicted', alpha=0.85)
axes[0].set_title(f'Actual vs Predicted — 2024 Test Set  |  MAPE = {test_mape:.3f}%', fontsize=13)
axes[0].set_ylabel('Demand (MW)'); axes[0].legend(fontsize=10)
jan = pred_df[pred_df['month'] == 1]
axes[1].plot(jan['datetime'], jan['actual'],    color='steelblue', lw=1.2, label='Actual')
axes[1].plot(jan['datetime'], jan['predicted'], color='orangered', lw=1.2, label='Predicted')
axes[1].set_title('Zoom — January 2024', fontsize=12); axes[1].legend()
plt.tight_layout()
plt.savefig('plot1_actual_vs_predicted.png', dpi=120, bbox_inches='tight')
plt.close()
print("  Saved: plot1_actual_vs_predicted.png")

# Plot 2: Feature Importance (Top 30)
fig, ax = plt.subplots(figsize=(10, 12))
top30  = imp_df.head(30)
colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, 30))
ax.barh(range(30), top30['importance'].values, color=colors)
ax.set_yticks(range(30)); ax.set_yticklabels(top30['feature'].values, fontsize=9)
ax.invert_yaxis()
ax.set_title('LightGBM — Top 30 Feature Importances', fontsize=13, fontweight='bold')
ax.set_xlabel('Importance Score')
plt.tight_layout()
plt.savefig('plot2_feature_importance.png', dpi=120, bbox_inches='tight')
plt.close()
print("  Saved: plot2_feature_importance.png")

# Plot 3: MAPE by Month and Hour
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
pred_df.groupby('month')['pct_error'].mean().plot(
    kind='bar', ax=axes[0], color='steelblue', edgecolor='navy')
axes[0].set_title('MAPE by Month (2024)'); axes[0].set_ylabel('MAPE %')
axes[0].set_xticklabels(
    ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'], rotation=45)
pred_df.groupby('hour')['pct_error'].mean().plot(
    kind='bar', ax=axes[1], color='coral', edgecolor='darkred')
axes[1].set_title('MAPE by Hour of Day (2024)'); axes[1].set_ylabel('MAPE %')
plt.tight_layout()
plt.savefig('plot3_mape_analysis.png', dpi=120, bbox_inches='tight')
plt.close()
print("  Saved: plot3_mape_analysis.png")

# Plot 4: Importance by Category
fig, ax = plt.subplots(figsize=(9, 5))
cat_imp.plot(kind='bar', ax=ax,
             color=plt.cm.Set2.colors[:len(cat_imp)], edgecolor='grey')
ax.set_title('Feature Importance by Category', fontsize=12)
ax.set_ylabel('Total Importance')
plt.xticks(rotation=30, ha='right')
plt.tight_layout()
plt.savefig('plot4_importance_by_category.png', dpi=120, bbox_inches='tight')
plt.close()
print("  Saved: plot4_importance_by_category.png")

# ----------------------------------------------------------------
# STEP 12 — SAVE CSVs
# ----------------------------------------------------------------
imp_df.to_csv('feature_importances.csv', index=False)
pred_df.to_csv('test_predictions_2024.csv', index=False)
print("  Saved: feature_importances.csv")
print("  Saved: test_predictions_2024.csv")

# ----------------------------------------------------------------
# DONE
# ----------------------------------------------------------------
print("\n" + "="*55)
print("  ALL DONE!")
print("="*55)
print(f"  MAPE  : {test_mape:.4f}%")
print(f"  MAE   : {test_mae:.2f} MW")
print(f"  RMSE  : {test_rmse:.2f} MW")
print(f"  R²    : {test_r2:.6f}")
print("="*55)
print("\n  Output files in your folder:")
print("    plot1_actual_vs_predicted.png")
print("    plot2_feature_importance.png")
print("    plot3_mape_analysis.png")
print("    plot4_importance_by_category.png")
print("    feature_importances.csv")
print("    test_predictions_2024.csv")
print()
