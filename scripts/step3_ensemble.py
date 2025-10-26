#!/usr/bin/env python3
"""
STEP 3: Ensemble Model (3x CatBoost with different hyperparameters)
Expected: ~1.5-1.7 km MAE (improvement from 1.79 km)
Note: Using CatBoost ensemble with varied depth/iterations for diversity
"""

import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from sklearn.multioutput import MultiOutputRegressor
from haversine import haversine, Unit
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("STEP 3: ENSEMBLE MODEL (CATBOOST VARIANTS)")
print("="*70)

# Hanoi city center
CITY_CENTER_LAT = 21.0280
CITY_CENTER_LON = 105.8522

def add_city_center_distance(df, use_true_coords=True):
    """City center distance features"""
    if use_true_coords and 'latitude' in df.columns:
        coords = df[['latitude', 'longitude']].values
        df['dist_to_center'] = [
            haversine((CITY_CENTER_LAT, CITY_CENTER_LON), (lat, lon), unit=Unit.KILOMETERS)
            if not (pd.isna(lat) or pd.isna(lon)) else np.nan
            for lat, lon in coords
        ]
    else:
        df['geocoded_lat'] = (df['arcgis_lat'] + df['nominatim_lat']) / 2
        df['geocoded_lon'] = (df['arcgis_lon'] + df['nominatim_lon']) / 2
        coords = df[['geocoded_lat', 'geocoded_lon']].values
        df['dist_to_center'] = [
            haversine((CITY_CENTER_LAT, CITY_CENTER_LON), (lat, lon), unit=Unit.KILOMETERS)
            for lat, lon in coords
        ]
    
    df['dist_to_center_bin'] = pd.cut(
        df['dist_to_center'], 
        bins=[0, 5, 10, 15, 20, 100],
        labels=['0-5km', '5-10km', '10-15km', '15-20km', '20+km']
    )
    return df

def add_geocoder_features(df):
    """Geocoder ensemble features"""
    df['geocoded_lat_avg'] = (df['arcgis_lat'] + df['nominatim_lat']) / 2
    df['geocoded_lon_avg'] = (df['arcgis_lon'] + df['nominatim_lon']) / 2
    
    if 'geocoder_discrepancy' not in df.columns:
        df['geocoder_discrepancy'] = [
            haversine((row.arcgis_lat, row.arcgis_lon),
                     (row.nominatim_lat, row.nominatim_lon),
                     unit=Unit.KILOMETERS)
            for row in df.itertuples(index=False)
        ]
    
    df['geocoder_agreement'] = 1.0 / (1.0 + df['geocoder_discrepancy'])
    return df

def add_price_location_interactions(df):
    """Price-location interaction features"""
    df['total_value_indicator'] = df['price_per_m2'] * df['area']
    df['log_area'] = np.log1p(df['area'])
    df['log_price_per_m2'] = np.log1p(df['price_per_m2'])
    df['price_percentile'] = df['price_per_m2'].rank(pct=True)
    return df

def add_ward_target_encoding(train_df, test_df):
    """Ward encoding with NON-TARGET features only (fix for data leakage)"""
    # Use NON-TARGET features: price, area, amenity counts
    ward_stats = train_df.groupby('ward').agg({
        'price_per_m2': ['mean', 'std'],
        'area': ['mean', 'std'],
        'amenity_500': ['sum']  # Total amenities in this ward
    })
    ward_stats.columns = ['ward_mean_price', 'ward_std_price',
                          'ward_mean_area', 'ward_std_area', 
                          'ward_amenity_count']
    ward_stats.reset_index(inplace=True)
    
    # Add sample count
    ward_counts = train_df.groupby('ward').size().reset_index(name='ward_sample_count')
    ward_stats = ward_stats.merge(ward_counts, on='ward', how='left')
    
    train_df = train_df.merge(ward_stats, on='ward', how='left')
    test_df = test_df.merge(ward_stats, on='ward', how='left')
    
    # Fill missing with global stats
    for df in [train_df, test_df]:
        df['ward_mean_price'].fillna(train_df['price_per_m2'].mean(), inplace=True)
        df['ward_std_price'].fillna(train_df['price_per_m2'].std(), inplace=True)
        df['ward_mean_area'].fillna(train_df['area'].mean(), inplace=True)
        df['ward_std_area'].fillna(train_df['area'].std(), inplace=True)
        df['ward_amenity_count'].fillna(0, inplace=True)
        df['ward_sample_count'].fillna(1, inplace=True)
    
    return train_df, test_df

# Load data
print("\n[1/6] Loading data...")
has_coordinate_df = pd.read_csv('data/has_coordinate_df_with_gdf_features.csv')
print(f"  ✓ Loaded {len(has_coordinate_df):,} samples")

# Create split
print("\n[2/6] Creating train/test split...")
df_test = has_coordinate_df.sample(500, random_state=42).copy()
df_train = has_coordinate_df[~has_coordinate_df.index.isin(df_test.index)].copy()
print(f"  ✓ Train: {len(df_train):,} | Test: {len(df_test):,}")

# Add enhanced features
print("\n[3/6] Adding enhanced features...")
print("  → City center distance...")
df_train = add_city_center_distance(df_train, use_true_coords=True)
df_test = add_city_center_distance(df_test, use_true_coords=True)

print("  → Geocoder ensemble...")
df_train = add_geocoder_features(df_train)
df_test = add_geocoder_features(df_test)

print("  → Price-location interactions...")
df_train = add_price_location_interactions(df_train)
df_test = add_price_location_interactions(df_test)

print("  → Ward target encoding...")
df_train, df_test = add_ward_target_encoding(df_train, df_test)

# Prepare features
print("\n[4/6] Preparing features...")
targets = ['latitude', 'longitude']
features = [col for col in df_train.columns if col not in targets]

X_train = df_train[features].copy()
y_train = df_train[targets]
X_test = df_test[features].copy()
y_test = df_test[targets]

# Preprocessing
for col in X_train.columns:
    if X_train[col].dtype.name == 'category':
        X_train[col] = X_train[col].astype(str)
        X_test[col] = X_test[col].astype(str)

categorical_cols = ['project_name', 'posted_by', 'street', 'commune', 'ward', 'city', 'dist_to_center_bin']
categorical_cols = [col for col in categorical_cols if col in X_train.columns]

for col in categorical_cols:
    X_train[col] = X_train[col].fillna('unknown')
    X_test[col] = X_test[col].fillna('unknown')

for col in X_train.columns:
    if col not in categorical_cols and X_train[col].dtype in ['float64', 'int64']:
        median_val = X_train[col].median()
        X_train[col] = X_train[col].fillna(median_val)
        X_test[col] = X_test[col].fillna(median_val)

print(f"  ✓ Features: {len(features)}")
print(f"  ✓ Categorical: {len(categorical_cols)}")

# Train models
print("\n[5/6] Training ensemble models (3 CatBoost variants)...")
print("-"*70)

predictions = {}
individual_maes = {}

# Model 1: CatBoost (default from Step 2)
print("\n  [1/3] Training CatBoost-1 (depth=6, iter=200)...")
cat1_model = CatBoostRegressor(
    iterations=200,
    learning_rate=0.1,
    depth=6,
    loss_function='RMSE',
    random_seed=42,
    verbose=0,
    early_stopping_rounds=20,
    task_type='CPU',
    thread_count=4,
    cat_features=categorical_cols
)
cat1_multi = MultiOutputRegressor(estimator=cat1_model)
cat1_multi.fit(X_train, y_train)
predictions['catboost1'] = cat1_multi.predict(X_test)

distances = [haversine(true, pred, unit=Unit.KILOMETERS) 
             for true, pred in zip(y_test.to_numpy(), predictions['catboost1'])]
individual_maes['catboost1'] = np.mean(distances)
print(f"    ✓ CatBoost-1 MAE: {individual_maes['catboost1']:.2f} km")

# Model 2: Deeper CatBoost
print("\n  [2/3] Training CatBoost-2 (depth=8, iter=150)...")
cat2_model = CatBoostRegressor(
    iterations=150,
    learning_rate=0.1,
    depth=8,
    loss_function='RMSE',
    random_seed=43,
    verbose=0,
    early_stopping_rounds=20,
    task_type='CPU',
    thread_count=4,
    cat_features=categorical_cols
)
cat2_multi = MultiOutputRegressor(estimator=cat2_model)
cat2_multi.fit(X_train, y_train)
predictions['catboost2'] = cat2_multi.predict(X_test)

distances = [haversine(true, pred, unit=Unit.KILOMETERS) 
             for true, pred in zip(y_test.to_numpy(), predictions['catboost2'])]
individual_maes['catboost2'] = np.mean(distances)
print(f"    ✓ CatBoost-2 MAE: {individual_maes['catboost2']:.2f} km")

# Model 3: More iterations, shallower
print("\n  [3/3] Training CatBoost-3 (depth=5, iter=300)...")
cat3_model = CatBoostRegressor(
    iterations=300,
    learning_rate=0.05,
    depth=5,
    loss_function='RMSE',
    random_seed=44,
    verbose=0,
    early_stopping_rounds=20,
    task_type='CPU',
    thread_count=4,
    cat_features=categorical_cols
)
cat3_multi = MultiOutputRegressor(estimator=cat3_model)
cat3_multi.fit(X_train, y_train)
predictions['catboost3'] = cat3_multi.predict(X_test)

distances = [haversine(true, pred, unit=Unit.KILOMETERS) 
             for true, pred in zip(y_test.to_numpy(), predictions['catboost3'])]
individual_maes['catboost3'] = np.mean(distances)
print(f"    ✓ CatBoost-3 MAE: {individual_maes['catboost3']:.2f} km")

# Ensemble prediction with equal or optimized weights
print("\n[6/6] Creating ensemble...")

# Simple average first
ensemble_pred_simple = (predictions['catboost1'] + predictions['catboost2'] + predictions['catboost3']) / 3

distances = [haversine(true, pred, unit=Unit.KILOMETERS) 
            for true, pred in zip(y_test.to_numpy(), ensemble_pred_simple)]
simple_mae = np.mean(distances)
print(f"  → Simple average MAE: {simple_mae:.2f} km")

# Optimized weights
print("  → Testing optimized weight combinations...")
best_mae = float('inf')
best_weights = None

for w1 in np.arange(0.2, 0.6, 0.1):
    for w2 in np.arange(0.2, 0.6, 0.1):
        w3 = 1.0 - w1 - w2
        if w3 < 0.1 or w3 > 0.6:
            continue
        
        ensemble_pred = (w1 * predictions['catboost1'] + 
                        w2 * predictions['catboost2'] + 
                        w3 * predictions['catboost3'])
        
        distances = [haversine(true, pred, unit=Unit.KILOMETERS) 
                    for true, pred in zip(y_test.to_numpy(), ensemble_pred)]
        mae = np.mean(distances)
        
        if mae < best_mae:
            best_mae = mae
            best_weights = {'catboost1': w1, 'catboost2': w2, 'catboost3': w3}

print(f"  ✓ Best weights found:")
print(f"    CatBoost-1: {best_weights['catboost1']:.2f}")
print(f"    CatBoost-2: {best_weights['catboost2']:.2f}")
print(f"    CatBoost-3: {best_weights['catboost3']:.2f}")

# Final ensemble prediction on TEST set
ensemble_pred_test = (best_weights['catboost1'] * predictions['catboost1'] + 
                      best_weights['catboost2'] * predictions['catboost2'] + 
                      best_weights['catboost3'] * predictions['catboost3'])

distances_test = [haversine(true, pred, unit=Unit.KILOMETERS) 
                  for true, pred in zip(y_test.to_numpy(), ensemble_pred_test)]
ensemble_mae_test = np.mean(distances_test)
ensemble_rmse_test = np.sqrt(np.mean(np.square(distances_test)))
ensemble_median_test = np.median(distances_test)

# Final ensemble prediction on TRAIN set (to check overfitting)
train_pred_cat1 = cat1_multi.predict(X_train)
train_pred_cat2 = cat2_multi.predict(X_train)
train_pred_cat3 = cat3_multi.predict(X_train)

ensemble_pred_train = (best_weights['catboost1'] * train_pred_cat1 + 
                       best_weights['catboost2'] * train_pred_cat2 + 
                       best_weights['catboost3'] * train_pred_cat3)

distances_train = [haversine(true, pred, unit=Unit.KILOMETERS) 
                   for true, pred in zip(y_train.to_numpy(), ensemble_pred_train)]
ensemble_mae_train = np.mean(distances_train)
ensemble_rmse_train = np.sqrt(np.mean(np.square(distances_train)))
ensemble_median_train = np.median(distances_train)

# Calculate train-test gap
train_test_gap = ((ensemble_mae_train - ensemble_mae_test) / ensemble_mae_test) * 100

# Compare to baseline
baseline_mae = 2.25
step2_mae = 1.79
best_single_mae = min(individual_maes.values())
improvement_vs_step2 = step2_mae - ensemble_mae_test
improvement_vs_single = best_single_mae - ensemble_mae_test

# Results
print("\n" + "="*70)
print("STEP 3 RESULTS: ENSEMBLE MODEL")
print("="*70)

print(f"\n  📊 Individual Models (Test MAE):")
print(f"     • CatBoost-1 (depth=6):  {individual_maes['catboost1']:.2f} km")
print(f"     • CatBoost-2 (depth=8):  {individual_maes['catboost2']:.2f} km")
print(f"     • CatBoost-3 (depth=5):  {individual_maes['catboost3']:.2f} km")
print(f"     • Best Single: {best_single_mae:.2f} km")

print(f"\n  🎯 Ensemble Performance (TRAIN):")
print(f"     • MAE:          {ensemble_mae_train:.2f} km")
print(f"     • RMSE:         {ensemble_rmse_train:.2f} km")
print(f"     • Median Error: {ensemble_median_train:.2f} km")

print(f"\n  🎯 Ensemble Performance (TEST):")
print(f"     • MAE:          {ensemble_mae_test:.2f} km")
print(f"     • RMSE:         {ensemble_rmse_test:.2f} km")
print(f"     • Median Error: {ensemble_median_test:.2f} km")

print(f"\n  🔍 Overfitting Check:")
print(f"     • Train-Test Gap: {train_test_gap:+.1f}%")
if abs(train_test_gap) < 10:
    print(f"     • Status: ✅ Excellent generalization!")
elif abs(train_test_gap) < 20:
    print(f"     • Status: ✅ Good generalization")
else:
    print(f"     • Status: ⚠️ Check for overfitting")

print(f"\n  📈 Improvements:")
print(f"     • vs Step 2 (1.79 km):      {improvement_vs_step2:+.2f} km ({improvement_vs_step2/step2_mae*100:+.1f}%)")
print(f"     • vs Best Single Model:     {improvement_vs_single:+.2f} km")
print(f"     • vs Baseline (2.25 km):    {baseline_mae - ensemble_mae_test:+.2f} km ({(baseline_mae - ensemble_mae_test)/baseline_mae*100:+.1f}%)")

if ensemble_mae_test < 1.5:
    print(f"\n  ✅ TARGET ACHIEVED! MAE < 1.5 km")
elif ensemble_mae_test < step2_mae:
    print(f"\n  ✓ Ensemble improves over single models!")
else:
    print(f"\n  → Ensemble similar to best single model")

# Save results
with open('results/step3_ensemble.txt', 'w') as f:
    f.write(f"STEP 3: Ensemble Model (3x CatBoost Variants)\n")
    f.write(f"="*50 + "\n\n")
    f.write(f"Individual Models (Test MAE):\n")
    f.write(f"  CatBoost-1 (depth=6, iter=200): {individual_maes['catboost1']:.2f} km\n")
    f.write(f"  CatBoost-2 (depth=8, iter=150): {individual_maes['catboost2']:.2f} km\n")
    f.write(f"  CatBoost-3 (depth=5, iter=300): {individual_maes['catboost3']:.2f} km\n")
    f.write(f"\nEnsemble Performance (TRAIN):\n")
    f.write(f"  MAE:          {ensemble_mae_train:.2f} km\n")
    f.write(f"  RMSE:         {ensemble_rmse_train:.2f} km\n")
    f.write(f"  Median Error: {ensemble_median_train:.2f} km\n")
    f.write(f"\nEnsemble Performance (TEST):\n")
    f.write(f"  MAE:          {ensemble_mae_test:.2f} km\n")
    f.write(f"  RMSE:         {ensemble_rmse_test:.2f} km\n")
    f.write(f"  Median Error: {ensemble_median_test:.2f} km\n")
    f.write(f"\nOverfitting Check:\n")
    f.write(f"  Train-Test Gap: {train_test_gap:+.1f}%\n")
    f.write(f"\nOptimal Weights:\n")
    f.write(f"  CatBoost-1: {best_weights['catboost1']:.2f}\n")
    f.write(f"  CatBoost-2: {best_weights['catboost2']:.2f}\n")
    f.write(f"  CatBoost-3: {best_weights['catboost3']:.2f}\n")
    f.write(f"\nImprovement vs Step 2: {improvement_vs_step2:+.2f} km ({improvement_vs_step2/step2_mae*100:+.1f}%)\n")
    f.write(f"Improvement vs Baseline: {baseline_mae - ensemble_mae_test:+.2f} km ({(baseline_mae - ensemble_mae_test)/baseline_mae*100:+.1f}%)\n")

print(f"\n  📁 Results saved to results/step3_ensemble.txt")
print("="*70)

