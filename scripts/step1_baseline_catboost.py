#!/usr/bin/env python3
"""
STEP 1: Baseline CatBoost Model (Original)
Expected: ~2.39 km MAE
"""

import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from sklearn.multioutput import MultiOutputRegressor
from haversine import haversine, Unit
import warnings
warnings.filterwarnings('ignore')

print("STEP 1: BASELINE CATBOOST MODEL")

# Load data
print("\n[1/4] Loading data...")
has_coordinate_df = pd.read_csv('data/has_coordinate_df_with_gdf_features.csv')
print(f"  ✓ Loaded {len(has_coordinate_df):,} samples")

# Create train/test split
print("\n[2/4] Creating train/test split...")
df_test = has_coordinate_df.sample(500, random_state=42).copy()
df_train = has_coordinate_df[~has_coordinate_df.index.isin(df_test.index)].copy()
print(f"  ✓ Train: {len(df_train):,} | Test: {len(df_test):,}")

# Prepare features
print("\n[3/4] Preparing features...")
targets = ['latitude', 'longitude']
features = [col for col in df_train.columns if col not in targets]

X_train = df_train[features].copy()
y_train = df_train[targets]
X_test = df_test[features].copy()
y_test = df_test[targets]

# Convert categories to strings
for col in X_train.columns:
    if X_train[col].dtype.name == 'category':
        X_train[col] = X_train[col].astype(str)
        X_test[col] = X_test[col].astype(str)

# Identify and handle categorical columns
categorical_cols = ['project_name', 'posted_by', 'street', 'commune', 'ward', 'city']
categorical_cols = [col for col in categorical_cols if col in X_train.columns]

for col in categorical_cols:
    X_train[col] = X_train[col].fillna('unknown')
    X_test[col] = X_test[col].fillna('unknown')

# Fill numeric NaNs
for col in X_train.columns:
    if col not in categorical_cols and X_train[col].dtype in ['float64', 'int64']:
        median_val = X_train[col].median()
        X_train[col] = X_train[col].fillna(median_val)
        X_test[col] = X_test[col].fillna(median_val)

print(f"  ✓ Features: {len(features)}")
print(f"  ✓ Categorical: {len(categorical_cols)}")

# Train model
print("\n[4/4] Training CatBoost...")
print("-"*70)

catboost_model = CatBoostRegressor(
    iterations=500,
    learning_rate=0.1,
    depth=6,
    loss_function='RMSE',
    # random_seed=42,
    verbose=50,
    # early_stopping_rounds=20,
    task_type='CPU',
    thread_count=4,
    cat_features=categorical_cols
)

multi_output_model = MultiOutputRegressor(estimator=catboost_model)
multi_output_model.fit(X_train, y_train)

# Evaluate on TEST set
y_predict_test = multi_output_model.predict(X_test)
distances_test = [haversine(true, pred, unit=Unit.KILOMETERS) 
                  for true, pred in zip(y_test.to_numpy(), y_predict_test)]

mae_test = np.mean(distances_test)
rmse_test = np.sqrt(np.mean(np.square(distances_test)))
median_test = np.median(distances_test)

# Evaluate on TRAIN set (to check overfitting)
y_predict_train = multi_output_model.predict(X_train)
distances_train = [haversine(true, pred, unit=Unit.KILOMETERS) 
                   for true, pred in zip(y_train.to_numpy(), y_predict_train)]

mae_train = np.mean(distances_train)
rmse_train = np.sqrt(np.mean(np.square(distances_train)))
median_train = np.median(distances_train)

# Results
print("\n" + "="*70)
print("STEP 1 RESULTS: BASELINE")
print("="*70)
print(f"\n  📊 Train Performance:")
print(f"     • MAE:          {mae_train:.2f} km")
print(f"     • RMSE:         {rmse_train:.2f} km")
print(f"     • Median Error: {median_train:.2f} km")
print(f"\n  📊 Test Performance:")
print(f"     • MAE:          {mae_test:.2f} km")
print(f"     • RMSE:         {rmse_test:.2f} km")
print(f"     • Median Error: {median_test:.2f} km")
print(f"\n  🔍 Overfitting Check:")
print(f"     • Train-Test Gap: {mae_train - mae_test:+.2f} km ({((mae_train - mae_test)/mae_test * 100):+.1f}%)")
print(f"\n  📁 Saving results to results/step1_baseline.txt")

# Save results
with open('results/step1_baseline.txt', 'w') as f:
    f.write(f"STEP 1: Baseline CatBoost Model\n")
    f.write(f"="*50 + "\n\n")
    f.write(f"TRAIN Performance:\n")
    f.write(f"  MAE:          {mae_train:.2f} km\n")
    f.write(f"  RMSE:         {rmse_train:.2f} km\n")
    f.write(f"  Median Error: {median_train:.2f} km\n\n")
    f.write(f"TEST Performance:\n")
    f.write(f"  MAE:          {mae_test:.2f} km\n")
    f.write(f"  RMSE:         {rmse_test:.2f} km\n")
    f.write(f"  Median Error: {median_test:.2f} km\n\n")
    f.write(f"Overfitting Check:\n")
    f.write(f"  Train-Test Gap: {mae_train - mae_test:+.2f} km ({((mae_train - mae_test)/mae_test * 100):+.1f}%)\n\n")
    f.write(f"Dataset Info:\n")
    f.write(f"  Features used: {len(features)}\n")
    f.write(f"  Train samples: {len(df_train)}\n")
    f.write(f"  Test samples:  {len(df_test)}\n")

print("="*70)

