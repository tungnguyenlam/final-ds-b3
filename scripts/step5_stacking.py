#!/usr/bin/env python3
"""
Step 5: Stacking Meta-Model
Train a meta-learner on top of base model predictions using out-of-fold predictions.
"""

import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from haversine import haversine, Unit
import json
import time
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

print("\n" + "="*70)
print("STEP 5: STACKING META-MODEL")
print("="*70 + "\n")

start_time = time.time()

# Create results directory
Path("results").mkdir(exist_ok=True)

# Hanoi city center
CITY_CENTER_LAT = 21.0280
CITY_CENTER_LON = 105.8522

# ============================================================================
# FEATURE ENGINEERING FUNCTIONS (from Step 2)
# ============================================================================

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

# ============================================================================
# LOAD AND PREPARE DATA
# ============================================================================

print("[1/7] Loading data...")
has_coordinate_df = pd.read_csv('data/has_coordinate_df_with_gdf_features.csv')
print(f"  ✓ Loaded {len(has_coordinate_df):,} samples")

# Create split
print("\n[2/7] Creating train/test split...")
df_test = has_coordinate_df.sample(500, random_state=42).copy()
df_train = has_coordinate_df[~has_coordinate_df.index.isin(df_test.index)].copy()
print(f"  ✓ Train: {len(df_train):,} | Test: {len(df_test):,}")

# Add enhanced features
print("\n[3/7] Adding enhanced features...")
df_train = add_city_center_distance(df_train, use_true_coords=True)
df_test = add_city_center_distance(df_test, use_true_coords=True)
df_train = add_geocoder_features(df_train)
df_test = add_geocoder_features(df_test)
df_train = add_price_location_interactions(df_train)
df_test = add_price_location_interactions(df_test)
df_train, df_test = add_ward_target_encoding(df_train, df_test)
print(f"  ✓ Features added")

# Prepare features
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

print(f"  ✓ Preprocessed {len(features)} features")

# ============================================================================
# LOAD BEST PARAMETERS FROM STEP 4
# ============================================================================

print("\n[4/7] Loading optimized parameters from Step 4...")
with open('results/step4_best_params.json', 'r') as f:
    best_params = json.load(f)

print(f"  ✓ Loaded best parameters (MAE from Step 4: 1.41 km)")

# ============================================================================
# GENERATE OUT-OF-FOLD PREDICTIONS
# ============================================================================

print("\n[5/7] Generating out-of-fold predictions with 5-fold CV...")
print("  → This creates diverse base model predictions for stacking")

n_folds = 5
kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)

# Storage for OOF predictions
oof_preds = np.zeros((len(X_train), 2, 3))  # (samples, coords, models)
test_preds = np.zeros((len(X_test), 2, 3))   # (samples, coords, models)

# Define 3 model variants (similar to Step 3 ensemble)
model_configs = [
    {'name': 'Model-1', **best_params, 'depth': best_params['depth'], 'iterations': best_params['iterations']},
    {'name': 'Model-2', **best_params, 'depth': best_params['depth']+1, 'iterations': best_params['iterations']-50},
    {'name': 'Model-3', **best_params, 'depth': best_params['depth']-1, 'iterations': best_params['iterations']+50},
]

for model_idx, config in enumerate(model_configs):
    model_name = config.pop('name')
    print(f"\n  → Training {model_name} (depth={config['depth']}, iter={config['iterations']})...")
    
    fold_test_preds = []
    
    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X_train)):
        # Split data
        X_fold_train = X_train.iloc[train_idx]
        y_fold_train = y_train.iloc[train_idx]
        X_fold_val = X_train.iloc[val_idx]
        
        # Train models
        params = {**config, 'loss_function': 'RMSE', 'cat_features': categorical_cols, 
                  'verbose': False, 'random_state': 42, 'thread_count': 4}
        
        model_lat = CatBoostRegressor(**params)
        model_lon = CatBoostRegressor(**params)
        
        model_lat.fit(X_fold_train, y_fold_train['latitude'])
        model_lon.fit(X_fold_train, y_fold_train['longitude'])
        
        # OOF predictions
        oof_preds[val_idx, 0, model_idx] = model_lat.predict(X_fold_val)
        oof_preds[val_idx, 1, model_idx] = model_lon.predict(X_fold_val)
        
        # Test predictions
        fold_test_preds.append([
            model_lat.predict(X_test),
            model_lon.predict(X_test)
        ])
    
    # Average test predictions across folds
    test_preds[:, 0, model_idx] = np.mean([p[0] for p in fold_test_preds], axis=0)
    test_preds[:, 1, model_idx] = np.mean([p[1] for p in fold_test_preds], axis=0)
    
    print(f"    ✓ {model_name} complete (5 folds trained)")

print("\n  ✓ All out-of-fold predictions generated")

# ============================================================================
# TRAIN META-LEARNER
# ============================================================================

print("\n[6/7] Training meta-learner (Ridge regression)...")

# Reshape OOF predictions for meta-model: (samples, 6 features)
# Features: [model1_lat, model1_lon, model2_lat, model2_lon, model3_lat, model3_lon]
oof_meta_features = oof_preds.reshape(len(X_train), -1)
test_meta_features = test_preds.reshape(len(X_test), -1)

# Train meta-model
meta_model = MultiOutputRegressor(Ridge(alpha=1.0))
meta_model.fit(oof_meta_features, y_train)

# Meta-model predictions on TEST set
meta_predictions_test = meta_model.predict(test_meta_features)

# Calculate TEST metrics
distances_test = [haversine(true, pred, unit=Unit.KILOMETERS) 
                  for true, pred in zip(y_test.to_numpy(), meta_predictions_test)]
mae_test = np.mean(distances_test)
rmse_test = np.sqrt(np.mean(np.square(distances_test)))
median_error_test = np.median(distances_test)

# Meta-model predictions on TRAIN set (using OOF predictions)
meta_predictions_train = meta_model.predict(oof_meta_features)

# Calculate TRAIN metrics
distances_train = [haversine(true, pred, unit=Unit.KILOMETERS) 
                   for true, pred in zip(y_train.to_numpy(), meta_predictions_train)]
mae_train = np.mean(distances_train)
rmse_train = np.sqrt(np.mean(np.square(distances_train)))
median_error_train = np.median(distances_train)

# Calculate train-test gap
train_test_gap = ((mae_train - mae_test) / mae_test) * 100

print(f"  ✓ Meta-learner trained")
print(f"  → Train MAE: {mae_train:.2f} km | Test MAE: {mae_test:.2f} km")

# Also calculate simple average for comparison
simple_avg_preds = test_preds.mean(axis=2)  # Shape: (n_samples, 2)
distances_avg = [haversine(tuple(true), tuple(pred), unit=Unit.KILOMETERS) 
                 for true, pred in zip(y_test.to_numpy(), simple_avg_preds)]
simple_mae = np.mean(distances_avg)

# ============================================================================
# SAVE RESULTS
# ============================================================================

print("\n[7/7] Saving results...")

elapsed_time = time.time() - start_time

# Baselines for comparison
step3_mae = 1.74
step4_mae = 1.41

results_text = f"""STEP 5: STACKING META-MODEL RESULTS
{'='*70}

Training Data: {len(X_train):,} samples
Test Data: {len(X_test):,} samples
Base Features: {len(features)}
Meta Features: 6 (3 models × 2 coordinates)

STACKING APPROACH:
{'-'*70}
Base Models: 3 CatBoost variants with optimized hyperparameters
  - Model 1: depth={model_configs[0]['depth']}, iterations={model_configs[0]['iterations']}
  - Model 2: depth={model_configs[1]['depth']}, iterations={model_configs[1]['iterations']}
  - Model 3: depth={model_configs[2]['depth']}, iterations={model_configs[2]['iterations']}

Training Strategy: 5-fold cross-validation for out-of-fold predictions
Meta-Learner: Ridge Regression (alpha=1.0)

PERFORMANCE METRICS (TRAIN):
{'-'*70}
MAE (Mean Absolute Error):    {mae_train:.2f} km
RMSE (Root Mean Squared):     {rmse_train:.2f} km
Median Error:                 {median_error_train:.2f} km

PERFORMANCE METRICS (TEST):
{'-'*70}
MAE (Mean Absolute Error):    {mae_test:.2f} km
RMSE (Root Mean Squared):     {rmse_test:.2f} km
Median Error:                 {median_error_test:.2f} km

OVERFITTING CHECK:
{'-'*70}
Train-Test Gap:               {train_test_gap:+.1f}%

COMPARISON:
{'-'*70}
Step 3 (Ensemble):            {step3_mae:.2f} km
Step 4 (Optimized):           {step4_mae:.2f} km
Step 5 (Stacking):            {mae_test:.2f} km
Simple Average (baseline):    {simple_mae:.2f} km

Improvement from Step 4:      {step4_mae - mae_test:+.2f} km ({((step4_mae - mae_test) / step4_mae * 100):+.1f}%)
Total Improvement from Step 3: {step3_mae - mae_test:+.2f} km ({((step3_mae - mae_test) / step3_mae * 100):+.1f}%)

Runtime: {elapsed_time:.1f}s
"""

results_file = 'results/step5_stacking.txt'
with open(results_file, 'w') as f:
    f.write(results_text)

print(results_text)
print(f"✓ Results saved to {results_file}")

print("\n" + "="*70)
print("STEP 5 COMPLETE!")
print("="*70)

