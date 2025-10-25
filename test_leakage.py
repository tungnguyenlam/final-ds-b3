#!/usr/bin/env python3
"""
Quick test to demonstrate the impact of target leakage
"""

import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from haversine import haversine, Unit
from sklearn.model_selection import train_test_split

print("\n" + "="*70)
print("TESTING: Impact of Target Leakage in Ward Encoding")
print("="*70 + "\n")

# Load data
df = pd.read_csv('data/has_coordinate_df_with_gdf_features.csv')
print(f"Loaded: {len(df):,} samples\n")

# Split
train_df, test_df = train_test_split(df, test_size=500, random_state=42)

# Select features (minimal set for quick test)
base_features = ['price_per_m2', 'area', 'arcgis_lat', 'arcgis_lon', 
                 'nominatim_lat', 'nominatim_lon', 'ward']
targets = ['latitude', 'longitude']

# ============================================================================
# TEST 1: WITH LEAKAGE (Original approach)
# ============================================================================

print("[1/2] Testing WITH target leakage...")

train_leaky = train_df.copy()
test_leaky = test_df.copy()

# Add LEAKY ward features (using target)
ward_stats_leaky = train_leaky.groupby('ward')[['latitude', 'longitude']].mean()
ward_stats_leaky.columns = ['ward_mean_lat', 'ward_mean_lon']
ward_stats_leaky.reset_index(inplace=True)

train_leaky = train_leaky.merge(ward_stats_leaky, on='ward', how='left')
test_leaky = test_leaky.merge(ward_stats_leaky, on='ward', how='left')

train_leaky['ward_mean_lat'].fillna(train_leaky['latitude'].mean(), inplace=True)
train_leaky['ward_mean_lon'].fillna(train_leaky['longitude'].mean(), inplace=True)

features_leaky = base_features + ['ward_mean_lat', 'ward_mean_lon']
X_train_leaky = train_leaky[features_leaky].copy()
X_test_leaky = test_leaky[features_leaky].copy()

# Fill NaN wards
X_train_leaky['ward'].fillna('unknown', inplace=True)
X_test_leaky['ward'].fillna('unknown', inplace=True)

# Train model
model_leaky = CatBoostRegressor(
    iterations=200,
    depth=6,
    learning_rate=0.1,
    loss_function='RMSE',
    cat_features=['ward'],
    verbose=False,
    random_state=42
)

model_leaky.fit(X_train_leaky, train_leaky['latitude'])
pred_lat_leaky = model_leaky.predict(X_test_leaky)

# For simplicity, just evaluate latitude error (degrees to km)
errors_leaky = np.abs(test_leaky['latitude'].values - pred_lat_leaky) * 111  # 1 degree ≈ 111 km
mae_leaky = np.mean(errors_leaky)

print(f"  MAE WITH leakage: {mae_leaky:.2f} km ⚠️\n")

# ============================================================================
# TEST 2: WITHOUT LEAKAGE (Fixed approach)
# ============================================================================

print("[2/2] Testing WITHOUT target leakage...")

train_clean = train_df.copy()
test_clean = test_df.copy()

# Add NON-LEAKY ward features (using price/area, NOT lat/lon)
ward_stats_clean = train_clean.groupby('ward')[['price_per_m2', 'area']].mean()
ward_stats_clean.columns = ['ward_mean_price', 'ward_mean_area']
ward_stats_clean.reset_index(inplace=True)

train_clean = train_clean.merge(ward_stats_clean, on='ward', how='left')
test_clean = test_clean.merge(ward_stats_clean, on='ward', how='left')

train_clean['ward_mean_price'].fillna(train_clean['price_per_m2'].mean(), inplace=True)
train_clean['ward_mean_area'].fillna(train_clean['area'].mean(), inplace=True)

features_clean = base_features + ['ward_mean_price', 'ward_mean_area']
X_train_clean = train_clean[features_clean].copy()
X_test_clean = test_clean[features_clean].copy()

# Fill NaN wards
X_train_clean['ward'].fillna('unknown', inplace=True)
X_test_clean['ward'].fillna('unknown', inplace=True)

# Train model (same params)
model_clean = CatBoostRegressor(
    iterations=200,
    depth=6,
    learning_rate=0.1,
    loss_function='RMSE',
    cat_features=['ward'],
    verbose=False,
    random_state=42
)

model_clean.fit(X_train_clean, train_clean['latitude'])
pred_lat_clean = model_clean.predict(X_test_clean)

# For simplicity, just evaluate latitude error (degrees to km)
errors_clean = np.abs(test_clean['latitude'].values - pred_lat_clean) * 111  # 1 degree ≈ 111 km
mae_clean = np.mean(errors_clean)

print(f"  MAE WITHOUT leakage: {mae_clean:.2f} km ✅\n")

# ============================================================================
# COMPARISON
# ============================================================================

print("="*70)
print("RESULTS COMPARISON")
print("="*70)
print(f"\nWith target leakage (INVALID):    {mae_leaky:.2f} km ⚠️")
print(f"Without leakage (VALID):          {mae_clean:.2f} km ✅")
print(f"\nArtificial improvement:           {mae_clean - mae_leaky:.2f} km ({((mae_clean - mae_leaky)/mae_clean * 100):.1f}%)")
print(f"\n{'🚨 LEAKAGE DETECTED!' if mae_leaky < mae_clean * 0.8 else 'Models similar'}")

# Feature importance comparison
print("\n" + "="*70)
print("FEATURE IMPORTANCE (Top 5)")
print("="*70)

feat_imp_leaky = pd.DataFrame({
    'feature': X_train_leaky.columns,
    'importance': model_leaky.feature_importances_
}).sort_values('importance', ascending=False)

feat_imp_clean = pd.DataFrame({
    'feature': X_train_clean.columns,
    'importance': model_clean.feature_importances_
}).sort_values('importance', ascending=False)

print("\nWITH leakage (Top 5):")
for idx, row in feat_imp_leaky.head(5).iterrows():
    flag = "⚠️" if 'ward_mean_lat' in row['feature'] or 'ward_mean_lon' in row['feature'] else ""
    print(f"  {row['feature']:20s}  {row['importance']:.4f} {flag}")

print("\nWITHOUT leakage (Top 5):")
for idx, row in feat_imp_clean.head(5).iterrows():
    print(f"  {row['feature']:20s}  {row['importance']:.4f}")

print("\n" + "="*70)
print("CONCLUSION")
print("="*70)
print(f"""
The leaky model achieved {mae_leaky:.2f} km by essentially "memorizing" ward locations.
The honest model achieves {mae_clean:.2f} km using only legitimate features.

All previous results (1.41 km MAE) were INVALID due to this leakage.
We need to re-run all experiments with the fixed code.
""")

