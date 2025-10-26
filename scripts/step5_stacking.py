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

# ============================================================================
# LOAD AND PREPARE DATA
# ============================================================================

print("[1/6] Loading data...")
has_coordinate_df = pd.read_csv('data/has_coordinate_df_with_gdf_features.csv')
print(f"  ✓ Loaded {len(has_coordinate_df):,} samples")

# Create split
print("\n[2/6] Creating train/test split...")
df_test = has_coordinate_df.sample(500, random_state=42).copy()
df_train = has_coordinate_df[~has_coordinate_df.index.isin(df_test.index)].copy()
print(f"  ✓ Train: {len(df_train):,} | Test: {len(df_test):,}")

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

print("\n[3/6] Loading optimized parameters from Step 4...")
with open('results/step4_best_params.json', 'r') as f:
    best_params = json.load(f)

print(f"  ✓ Loaded best parameters (MAE from Step 4: 1.41 km)")

# ============================================================================
# GENERATE OUT-OF-FOLD PREDICTIONS
# ============================================================================

print("\n[4/6] Generating out-of-fold predictions with 5-fold CV...")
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

print("\n[5/6] Training meta-learner (Ridge regression)...")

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

print("\n[6/6] Saving results...")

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

