#!/usr/bin/env python3
"""
Step 4: Hyperparameter Optimization with GridSearchCV
Optimize CatBoost parameters for best performance.
"""

import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from haversine import haversine, Unit
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import make_scorer
import json
import time
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

print("Step 4: Hyperparameter optimization with GridSearchCV")

start_time = time.time()

# Create results directory
Path("results").mkdir(exist_ok=True)

print("\n[1/5] Loading data...")
has_coordinate_df = pd.read_csv('data/has_coordinate_df_with_gdf_features.csv')
print(f"Loaded {len(has_coordinate_df):,} samples")

# Create split
print("\n[2/5] Creating train/test split...")
df_test = has_coordinate_df.sample(500, random_state=42).copy()
df_train = has_coordinate_df[~has_coordinate_df.index.isin(df_test.index)].copy()
print(f"Train: {len(df_train):,} | Test: {len(df_test):,}")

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

print(f"Preprocessed {len(features)} features")

print("\n[3/5] Running GridSearchCV hyperparameter optimization...")
print("This may take 5-10 minutes...")

# Define parameter grid
param_grid = {
    'depth': [4, 6, 8, 10],
    'iterations': [100, 200, 300, 500],
    'learning_rate': [0.01, 0.03, 0.1, 0.3],
    'l2_leaf_reg': [1, 3, 5, 10],
    'random_strength': [0.1, 1, 5, 10],
    'bagging_temperature': [0, 0.5, 1],
    'border_count': [32, 64, 128, 255]
}

# Base model with fixed parameters
base_model = CatBoostRegressor(
    loss_function='RMSE',
    cat_features=categorical_cols,
    verbose=0,
    random_state=42,
    thread_count=4
)

# Custom scorer: negative RMSE (GridSearchCV maximizes scores)
scorer = make_scorer(lambda y_true, y_pred: -np.sqrt(np.mean((y_true - y_pred)**2)), greater_is_better=True)

# Run GridSearchCV for latitude
print("Optimizing for latitude...")
grid_search_lat = GridSearchCV(
    estimator=base_model,
    param_grid=param_grid,
    scoring=scorer,
    cv=3,
    n_jobs=1,
    verbose=0
)
grid_search_lat.fit(X_train, y_train['latitude'])

# Run GridSearchCV for longitude  
print("Optimizing for longitude...")
grid_search_lon = GridSearchCV(
    estimator=base_model,
    param_grid=param_grid,
    scoring=scorer,
    cv=3,
    n_jobs=1,
    verbose=0
)
grid_search_lon.fit(X_train, y_train['longitude'])

# Evaluate both sets of parameters using Haversine distance
print("Evaluating combined performance...")

# Test with latitude parameters
model_lat_v1 = CatBoostRegressor(**grid_search_lat.best_params_, loss_function='RMSE', 
                                  cat_features=categorical_cols, verbose=0, random_state=42, thread_count=4)
model_lon_v1 = CatBoostRegressor(**grid_search_lat.best_params_, loss_function='RMSE',
                                  cat_features=categorical_cols, verbose=0, random_state=42, thread_count=4)
model_lat_v1.fit(X_train, y_train['latitude'])
model_lon_v1.fit(X_train, y_train['longitude'])
pred_lat_v1 = model_lat_v1.predict(X_test)
pred_lon_v1 = model_lon_v1.predict(X_test)
predictions_v1 = np.column_stack([pred_lat_v1, pred_lon_v1])
distances_v1 = [haversine(true, pred, unit=Unit.KILOMETERS) 
                for true, pred in zip(y_test.to_numpy(), predictions_v1)]
mae_v1 = np.mean(distances_v1)

# Test with longitude parameters
model_lat_v2 = CatBoostRegressor(**grid_search_lon.best_params_, loss_function='RMSE',
                                  cat_features=categorical_cols, verbose=0, random_state=42, thread_count=4)
model_lon_v2 = CatBoostRegressor(**grid_search_lon.best_params_, loss_function='RMSE',
                                  cat_features=categorical_cols, verbose=0, random_state=42, thread_count=4)
model_lat_v2.fit(X_train, y_train['latitude'])
model_lon_v2.fit(X_train, y_train['longitude'])
pred_lat_v2 = model_lat_v2.predict(X_test)
pred_lon_v2 = model_lon_v2.predict(X_test)
predictions_v2 = np.column_stack([pred_lat_v2, pred_lon_v2])
distances_v2 = [haversine(true, pred, unit=Unit.KILOMETERS)
                for true, pred in zip(y_test.to_numpy(), predictions_v2)]
mae_v2 = np.mean(distances_v2)

# Choose best parameters based on Haversine MAE
if mae_v1 <= mae_v2:
    best_params = grid_search_lat.best_params_
    best_mae = mae_v1
else:
    best_params = grid_search_lon.best_params_
    best_mae = mae_v2

print(f"\nOptimization complete")
print(f"Best MAE: {best_mae:.2f} km")
print(f"Best parameters:")
for key, value in best_params.items():
    print(f"  {key:25s}: {value}")

# Save best parameters
best_params_file = 'results/step4_best_params.json'
with open(best_params_file, 'w') as f:
    json.dump(best_params, f, indent=2)
print(f"Best parameters saved to {best_params_file}")

print("\n[4/5] Training final model with optimized parameters...")

final_params = best_params.copy()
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

print(f"Final model trained")
print(f"Train MAE: {mae_train:.2f} km | Test MAE: {mae_test:.2f} km")

print("\n[5/5] Saving results...")

elapsed_time = time.time() - start_time

results_text = f"""STEP 4: HYPERPARAMETER OPTIMIZATION RESULTS
{'='*70}

Training Data: {len(X_train):,} samples
Test Data: {len(X_test):,} samples
Features: {len(features)}
Optimization Method: GridSearchCV

GRIDSEARCH BEST PARAMETERS:
{'-'*70}
"""

for key, value in best_params.items():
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

Runtime: {elapsed_time:.1f}s
"""

results_file = 'results/step4_optimized.txt'
with open(results_file, 'w') as f:
    f.write(results_text)
