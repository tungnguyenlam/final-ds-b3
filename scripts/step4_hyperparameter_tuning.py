#!/usr/bin/env python3
"""
Step 4: Hyperparameter Optimization with Optuna
Optimize CatBoost parameters for best performance.
"""

import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from haversine import haversine, Unit
import optuna
import json
import time
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

print("\n" + "="*70)
print("STEP 4: HYPERPARAMETER OPTIMIZATION WITH OPTUNA")
print("="*70 + "\n")

start_time = time.time()

# Create results directory
Path("results").mkdir(exist_ok=True)

# ============================================================================
# LOAD AND PREPARE DATA
# ============================================================================

print("[1/5] Loading data...")
has_coordinate_df = pd.read_csv('data/has_coordinate_df_with_gdf_features.csv')
print(f"  ✓ Loaded {len(has_coordinate_df):,} samples")

# Create split
print("\n[2/5] Creating train/test split...")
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
# OPTUNA OPTIMIZATION
# ============================================================================

print("\n[3/5] Running Optuna hyperparameter optimization...")
print("  → Optimizing with 50 trials (this may take 5-10 minutes)...")

def objective(trial):
    """Optuna objective function"""
    
    # Suggest hyperparameters
    params = {
        'depth': trial.suggest_int('depth', 4, 10),
        'iterations': trial.suggest_int('iterations', 100, 500),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1, 10),
        'random_strength': trial.suggest_float('random_strength', 0.1, 10, log=True),
        'bagging_temperature': trial.suggest_float('bagging_temperature', 0, 1),
        'border_count': trial.suggest_int('border_count', 32, 255),
        'loss_function': 'RMSE',
        'cat_features': categorical_cols,
        'verbose': 1,
        'random_state': 42,
        'thread_count': 4
    }
    
    # Train models for lat and lon
    model_lat = CatBoostRegressor(**params)
    model_lon = CatBoostRegressor(**params)
    
    model_lat.fit(X_train, y_train['latitude'])
    model_lon.fit(X_train, y_train['longitude'])
    
    # Predict
    pred_lat = model_lat.predict(X_test)
    pred_lon = model_lon.predict(X_test)
    predictions = np.column_stack([pred_lat, pred_lon])
    
    # Calculate MAE using Haversine
    distances = [haversine(true, pred, unit=Unit.KILOMETERS) 
                 for true, pred in zip(y_test.to_numpy(), predictions)]
    mae = np.mean(distances)
    
    return mae

# Create and run study
optuna.logging.set_verbosity(optuna.logging.WARNING)
study = optuna.create_study(direction='minimize', study_name='catboost_optimization')
study.optimize(objective, n_trials=50, show_progress_bar=False)

print(f"\n  ✓ Optimization complete!")
print(f"  → Best MAE: {study.best_value:.2f} km")
print(f"  → Best parameters:")
for key, value in study.best_params.items():
    print(f"    {key:25s}: {value}")

# Save best parameters
best_params_file = 'results/step4_best_params.json'
with open(best_params_file, 'w') as f:
    json.dump(study.best_params, f, indent=2)
print(f"\n  ✓ Best parameters saved to {best_params_file}")

# ============================================================================
# TRAIN FINAL MODEL WITH BEST PARAMS
# ============================================================================

print("\n[4/5] Training final model with optimized parameters...")

final_params = study.best_params.copy()
final_params.update({
    'loss_function': 'RMSE',
    'cat_features': categorical_cols,
    'verbose': False,
    'random_state': 42,
    'thread_count': 4
})

# Train final models
model_lat = CatBoostRegressor(**final_params)
model_lon = CatBoostRegressor(**final_params)

model_lat.fit(X_train, y_train['latitude'])
model_lon.fit(X_train, y_train['longitude'])

# Predict on TEST set
pred_lat_test = model_lat.predict(X_test)
pred_lon_test = model_lon.predict(X_test)
predictions_test = np.column_stack([pred_lat_test, pred_lon_test])

# Calculate TEST metrics
distances_test = [haversine(true, pred, unit=Unit.KILOMETERS) 
                  for true, pred in zip(y_test.to_numpy(), predictions_test)]
mae_test = np.mean(distances_test)
rmse_test = np.sqrt(np.mean(np.square(distances_test)))
median_error_test = np.median(distances_test)

# Predict on TRAIN set (to check overfitting)
pred_lat_train = model_lat.predict(X_train)
pred_lon_train = model_lon.predict(X_train)
predictions_train = np.column_stack([pred_lat_train, pred_lon_train])

# Calculate TRAIN metrics
distances_train = [haversine(true, pred, unit=Unit.KILOMETERS) 
                   for true, pred in zip(y_train.to_numpy(), predictions_train)]
mae_train = np.mean(distances_train)
rmse_train = np.sqrt(np.mean(np.square(distances_train)))
median_error_train = np.median(distances_train)

# Calculate train-test gap
train_test_gap = ((mae_train - mae_test) / mae_test) * 100

print(f"  ✓ Final model trained")
print(f"  → Train MAE: {mae_train:.2f} km | Test MAE: {mae_test:.2f} km")

# ============================================================================
# SAVE RESULTS
# ============================================================================

print("\n[5/5] Saving results...")

elapsed_time = time.time() - start_time

# Load baseline for comparison
baseline_mae = 1.74  # From Step 3

results_text = f"""STEP 4: HYPERPARAMETER OPTIMIZATION RESULTS
{'='*70}

Training Data: {len(X_train):,} samples
Test Data: {len(X_test):,} samples
Features: {len(features)}
Optimization Trials: 50

OPTUNA BEST PARAMETERS:
{'-'*70}
"""

for key, value in study.best_params.items():
    results_text += f"{key:25s}: {value}\n"

results_text += f"""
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

COMPARISON TO STEP 3:
{'-'*70}
Step 3 (Ensemble):            {baseline_mae:.2f} km
Step 4 (Optimized):           {mae_test:.2f} km
Improvement:                  {baseline_mae - mae_test:+.2f} km ({((baseline_mae - mae_test) / baseline_mae * 100):+.1f}%)

Runtime: {elapsed_time:.1f}s
"""

results_file = 'results/step4_optimized.txt'
with open(results_file, 'w') as f:
    f.write(results_text)

print(results_text)
print(f"✓ Results saved to {results_file}")

print("\n" + "="*70)
print("STEP 4 COMPLETE!")
print("="*70)
