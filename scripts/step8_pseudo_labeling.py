#!/usr/bin/env python3
"""
Step 8: Pseudo-Labeling with Unlabeled Data
Iteratively label 19,499 unlabeled samples to expand training set.
"""

import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from haversine import haversine, Unit
import json
import time
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

print("\n" + "="*70)
print("STEP 8: PSEUDO-LABELING WITH 19K UNLABELED SAMPLES")
print("="*70 + "\n")

start_time = time.time()

# Create results directory
Path("results").mkdir(exist_ok=True)

# Hanoi city center
CITY_CENTER_LAT = 21.0280
CITY_CENTER_LON = 105.8522

# ============================================================================
# FEATURE ENGINEERING FUNCTIONS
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
# LOAD DATA
# ============================================================================

print("[1/8] Loading data...")
# Labeled data
labeled_df = pd.read_csv('data/has_coordinate_df_with_gdf_features.csv')
print(f"  ✓ Loaded {len(labeled_df):,} labeled samples")

# All data (including unlabeled)
all_df = pd.read_csv('data/hanoi_listings_22432_dropPrice_augment_with_arcgis_nominatim.csv')
print(f"  ✓ Loaded {len(all_df):,} total samples")

# Identify unlabeled samples (those without true coordinates)
unlabeled_mask = pd.isna(all_df['latitude']) | pd.isna(all_df['longitude'])
unlabeled_df = all_df[unlabeled_mask].copy()

# Clean unlabeled data - convert string columns to numeric
for col in ['area', 'price_per_m2']:
    if col in unlabeled_df.columns:
        unlabeled_df[col] = pd.to_numeric(unlabeled_df[col], errors='coerce')

print(f"  ✓ Found {len(unlabeled_df):,} unlabeled samples for pseudo-labeling")

# ============================================================================
# PREPARE LABELED DATA
# ============================================================================

print("\n[2/8] Preparing labeled data...")
# Create test split (fixed for all rounds)
df_test = labeled_df.sample(500, random_state=42).copy()
df_train_initial = labeled_df[~labeled_df.index.isin(df_test.index)].copy()

print(f"  ✓ Initial train: {len(df_train_initial):,} | Test: {len(df_test):,}")

# ============================================================================
# PREPARE UNLABELED DATA
# ============================================================================

print("\n[3/8] Preparing unlabeled data for pseudo-labeling...")

# Need to merge with labeled_df columns structure
# Get the OSM features from labeled_df
osm_feature_cols = [col for col in labeled_df.columns if col not in all_df.columns]
print(f"  → {len(osm_feature_cols)} OSM feature columns need to be added to unlabeled data")

# For simplicity, fill OSM features with zeros or median values
for col in osm_feature_cols:
    if col in labeled_df.columns:
        if labeled_df[col].dtype in ['float64', 'int64']:
            unlabeled_df[col] = labeled_df[col].median()
        else:
            unlabeled_df[col] = labeled_df[col].mode()[0] if len(labeled_df[col].mode()) > 0 else 'unknown'

print(f"  ✓ Unlabeled data prepared with {len(unlabeled_df.columns)} features")

# ============================================================================
# LOAD BEST PARAMETERS
# ============================================================================

print("\n[4/8] Loading optimized parameters from Step 4...")
with open('results/step4_best_params.json', 'r') as f:
    best_params = json.load(f)
print(f"  ✓ Loaded best parameters")

# ============================================================================
# ITERATIVE PSEUDO-LABELING
# ============================================================================

print("\n[5/8] Starting iterative pseudo-labeling (3 rounds)...")

n_rounds = 3
confidence_thresholds = [0.8, 0.7, 0.6]  # Gradually relax
pseudo_labeled_history = []

# Start with initial training data
df_train_current = df_train_initial.copy()

for round_idx in range(n_rounds):
    print(f"\n  === ROUND {round_idx + 1}/{n_rounds} ===")
    conf_threshold = confidence_thresholds[round_idx]
    print(f"  → Confidence threshold: {conf_threshold}")
    print(f"  → Current training size: {len(df_train_current):,}")
    
    # Add features to current training data
    df_train_round = df_train_current.copy()
    df_test_round = df_test.copy()
    
    df_train_round = add_city_center_distance(df_train_round, use_true_coords=True)
    df_test_round = add_city_center_distance(df_test_round, use_true_coords=True)
    df_train_round = add_geocoder_features(df_train_round)
    df_test_round = add_geocoder_features(df_test_round)
    df_train_round = add_price_location_interactions(df_train_round)
    df_test_round = add_price_location_interactions(df_test_round)
    df_train_round, df_test_round = add_ward_target_encoding(df_train_round, df_test_round)
    
    # Prepare features
    targets = ['latitude', 'longitude']
    features = [col for col in df_train_round.columns if col not in targets]
    
    X_train = df_train_round[features].copy()
    y_train = df_train_round[targets]
    X_test = df_test_round[features].copy()
    y_test = df_test_round[targets]
    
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
    
    # Train teacher model
    print(f"  → Training teacher model...")
    params = {
        **best_params,
        'loss_function': 'RMSE',
        'cat_features': categorical_cols,
        'verbose': False,
        'random_state': 42 + round_idx,
        'thread_count': 4
    }
    
    model_lat = CatBoostRegressor(**params)
    model_lon = CatBoostRegressor(**params)
    
    model_lat.fit(X_train, y_train['latitude'])
    model_lon.fit(X_train, y_train['longitude'])
    
    # Evaluate current model
    pred_lat = model_lat.predict(X_test)
    pred_lon = model_lon.predict(X_test)
    predictions = np.column_stack([pred_lat, pred_lon])
    
    distances = [haversine(true, pred, unit=Unit.KILOMETERS) 
                 for true, pred in zip(y_test.to_numpy(), predictions)]
    current_mae = np.mean(distances)
    
    print(f"  → Teacher model MAE: {current_mae:.2f} km")
    
    # Generate pseudo-labels for unlabeled data
    print(f"  → Generating pseudo-labels...")
    
    # Prepare unlabeled data with same features
    df_unlabeled_round = unlabeled_df.copy()
    df_unlabeled_round = add_city_center_distance(df_unlabeled_round, use_true_coords=False)
    df_unlabeled_round = add_geocoder_features(df_unlabeled_round)
    df_unlabeled_round = add_price_location_interactions(df_unlabeled_round)
    
    # Add ward target encoding (use training stats)
    ward_stats = df_train_round.groupby('ward').agg({
        'latitude': ['mean', 'std', 'count'],
        'longitude': ['mean', 'std']
    })
    ward_stats.columns = ['ward_mean_lat', 'ward_std_lat', 'ward_sample_count',
                          'ward_mean_lon', 'ward_std_lon']
    ward_stats.reset_index(inplace=True)
    df_unlabeled_round = df_unlabeled_round.merge(ward_stats, on='ward', how='left')
    df_unlabeled_round['ward_mean_lat'].fillna(df_train_round['latitude'].mean(), inplace=True)
    df_unlabeled_round['ward_mean_lon'].fillna(df_train_round['longitude'].mean(), inplace=True)
    df_unlabeled_round['ward_std_lat'].fillna(0.01, inplace=True)
    df_unlabeled_round['ward_std_lon'].fillna(0.01, inplace=True)
    df_unlabeled_round['ward_sample_count'].fillna(1, inplace=True)
    
    X_unlabeled = df_unlabeled_round[features].copy()
    
    # Preprocess unlabeled data
    for col in X_unlabeled.columns:
        if X_unlabeled[col].dtype.name == 'category':
            X_unlabeled[col] = X_unlabeled[col].astype(str)
    
    for col in categorical_cols:
        if col in X_unlabeled.columns:
            X_unlabeled[col] = X_unlabeled[col].fillna('unknown')
    
    for col in X_unlabeled.columns:
        if col not in categorical_cols and X_unlabeled[col].dtype in ['float64', 'int64']:
            X_unlabeled[col] = X_unlabeled[col].fillna(X_train[col].median())
    
    # Predict
    pseudo_lat = model_lat.predict(X_unlabeled)
    pseudo_lon = model_lon.predict(X_unlabeled)
    
    # Filter by confidence (low geocoder discrepancy)
    high_conf_mask = df_unlabeled_round['geocoder_discrepancy'] < conf_threshold
    print(f"  → High confidence samples: {high_conf_mask.sum():,} ({high_conf_mask.sum()/len(df_unlabeled_round)*100:.1f}%)")
    
    if high_conf_mask.sum() == 0:
        print(f"  ✗ No high confidence samples found, stopping")
        break
    
    # Add pseudo-labeled samples to training data
    pseudo_labeled = df_unlabeled_round[high_conf_mask].copy()
    pseudo_labeled['latitude'] = pseudo_lat[high_conf_mask]
    pseudo_labeled['longitude'] = pseudo_lon[high_conf_mask]
    
    # Combine with existing training data
    df_train_current = pd.concat([df_train_current, pseudo_labeled], ignore_index=True)
    
    # Remove pseudo-labeled samples from unlabeled pool
    unlabeled_df = df_unlabeled_round[~high_conf_mask].copy()
    
    print(f"  ✓ Round {round_idx + 1} complete: Added {high_conf_mask.sum():,} samples")
    print(f"  → New training size: {len(df_train_current):,}")
    print(f"  → Remaining unlabeled: {len(unlabeled_df):,}")
    
    pseudo_labeled_history.append({
        'round': round_idx + 1,
        'threshold': conf_threshold,
        'added': high_conf_mask.sum(),
        'total_train': len(df_train_current),
        'mae': current_mae
    })

# ============================================================================
# TRAIN FINAL MODEL WITH AUGMENTED DATA
# ============================================================================

print("\n[6/8] Training final model with augmented dataset...")
print(f"  → Final training size: {len(df_train_current):,} (initial: {len(df_train_initial):,})")

# Prepare final data
df_train_final = df_train_current.copy()
df_test_final = df_test.copy()

df_train_final = add_city_center_distance(df_train_final, use_true_coords=True)
df_test_final = add_city_center_distance(df_test_final, use_true_coords=True)
df_train_final = add_geocoder_features(df_train_final)
df_test_final = add_geocoder_features(df_test_final)
df_train_final = add_price_location_interactions(df_train_final)
df_test_final = add_price_location_interactions(df_test_final)
df_train_final, df_test_final = add_ward_target_encoding(df_train_final, df_test_final)

X_train_final = df_train_final[features].copy()
y_train_final = df_train_final[targets]
X_test_final = df_test_final[features].copy()
y_test_final = df_test_final[targets]

# Preprocess
for col in X_train_final.columns:
    if X_train_final[col].dtype.name == 'category':
        X_train_final[col] = X_train_final[col].astype(str)
        X_test_final[col] = X_test_final[col].astype(str)

for col in categorical_cols:
    if col in X_train_final.columns:
        X_train_final[col] = X_train_final[col].fillna('unknown')
        X_test_final[col] = X_test_final[col].fillna('unknown')

for col in X_train_final.columns:
    if col not in categorical_cols and X_train_final[col].dtype in ['float64', 'int64']:
        median_val = X_train_final[col].median()
        X_train_final[col] = X_train_final[col].fillna(median_val)
        X_test_final[col] = X_test_final[col].fillna(median_val)

# Train final model
final_model_lat = CatBoostRegressor(**params)
final_model_lon = CatBoostRegressor(**params)

final_model_lat.fit(X_train_final, y_train_final['latitude'])
final_model_lon.fit(X_train_final, y_train_final['longitude'])

# Final predictions on TEST set
final_pred_lat_test = final_model_lat.predict(X_test_final)
final_pred_lon_test = final_model_lon.predict(X_test_final)
final_predictions_test = np.column_stack([final_pred_lat_test, final_pred_lon_test])

# Calculate TEST metrics
distances_test = [haversine(true, pred, unit=Unit.KILOMETERS) 
                  for true, pred in zip(y_test_final.to_numpy(), final_predictions_test)]
final_mae_test = np.mean(distances_test)
final_rmse_test = np.sqrt(np.mean(np.square(distances_test)))
final_median_test = np.median(distances_test)

# Final predictions on TRAIN set (to check overfitting)
final_pred_lat_train = final_model_lat.predict(X_train_final)
final_pred_lon_train = final_model_lon.predict(X_train_final)
final_predictions_train = np.column_stack([final_pred_lat_train, final_pred_lon_train])

# Calculate TRAIN metrics
distances_train = [haversine(true, pred, unit=Unit.KILOMETERS) 
                   for true, pred in zip(y_train_final.to_numpy(), final_predictions_train)]
final_mae_train = np.mean(distances_train)
final_rmse_train = np.sqrt(np.mean(np.square(distances_train)))
final_median_train = np.median(distances_train)

# Calculate train-test gap
train_test_gap = ((final_mae_train - final_mae_test) / final_mae_test) * 100

print(f"  ✓ Final model trained")
print(f"  → Train MAE: {final_mae_train:.2f} km | Test MAE: {final_mae_test:.2f} km")

# ============================================================================
# SAVE RESULTS
# ============================================================================

print("\n[7/8] Saving results...")

elapsed_time = time.time() - start_time

# Baselines for comparison
initial_mae = pseudo_labeled_history[0]['mae'] if pseudo_labeled_history else 1.41
step4_mae = 1.41

results_text = f"""STEP 8: PSEUDO-LABELING RESULTS
{'='*70}

Initial Labeled Data: {len(df_train_initial):,} samples
Final Training Data: {len(df_train_current):,} samples
Pseudo-Labeled Added: {len(df_train_current) - len(df_train_initial):,} samples
Test Data: {len(df_test):,} samples

PSEUDO-LABELING PROCESS:
{'-'*70}
"""

for hist in pseudo_labeled_history:
    results_text += f"""Round {hist['round']}: Confidence threshold {hist['threshold']}
  - Added: {hist['added']:,} samples
  - Total training: {hist['total_train']:,}
  - Teacher MAE: {hist['mae']:.2f} km
"""

results_text += f"""
FINAL PERFORMANCE METRICS (TRAIN):
{'-'*70}
MAE (Mean Absolute Error):    {final_mae_train:.2f} km
RMSE (Root Mean Squared):     {final_rmse_train:.2f} km
Median Error:                 {final_median_train:.2f} km

FINAL PERFORMANCE METRICS (TEST):
{'-'*70}
MAE (Mean Absolute Error):    {final_mae_test:.2f} km
RMSE (Root Mean Squared):     {final_rmse_test:.2f} km
Median Error:                 {final_median_test:.2f} km

OVERFITTING CHECK:
{'-'*70}
Train-Test Gap:               {train_test_gap:+.1f}%

COMPARISON:
{'-'*70}
Step 4 (Optimized):           {step4_mae:.2f} km
Round 1 (Initial):            {initial_mae:.2f} km
Step 8 (Pseudo-Labeled):      {final_mae_test:.2f} km

Improvement from Step 4:      {step4_mae - final_mae_test:+.2f} km ({((step4_mae - final_mae_test) / step4_mae * 100):+.1f}%)
Improvement from Round 1:     {initial_mae - final_mae_test:+.2f} km ({((initial_mae - final_mae_test) / initial_mae * 100):+.1f}%)

Data Augmentation:
  Original training: {len(df_train_initial):,}
  Final training: {len(df_train_current):,}
  Increase: {len(df_train_current) - len(df_train_initial):,} (+{(len(df_train_current) - len(df_train_initial)) / len(df_train_initial) * 100:.1f}%)

Runtime: {elapsed_time:.1f}s
"""

results_file = 'results/step8_pseudo_labeling.txt'
with open(results_file, 'w') as f:
    f.write(results_text)

print(results_text)
print(f"✓ Results saved to {results_file}")

print("\n" + "="*70)
print("STEP 8 COMPLETE!")
print("="*70)

