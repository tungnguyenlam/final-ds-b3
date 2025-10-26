#!/usr/bin/env python3
"""
Step 7: Hierarchical Prediction
Two-stage model: ward classification → ward-specific coordinate regression
"""

import pandas as pd
import numpy as np
from catboost import CatBoostRegressor, CatBoostClassifier
from haversine import haversine, Unit
import json
import time
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

print("\n" + "="*70)
print("STEP 7: HIERARCHICAL PREDICTION (Ward → Coordinates)")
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

# ============================================================================
# LOAD AND PREPARE DATA
# ============================================================================

print("[1/8] Loading data...")
has_coordinate_df = pd.read_csv('data/has_coordinate_df_with_gdf_features.csv')
print(f"  ✓ Loaded {len(has_coordinate_df):,} samples")

# Create split
print("\n[2/8] Creating train/test split...")
df_test = has_coordinate_df.sample(500, random_state=42).copy()
df_train = has_coordinate_df[~has_coordinate_df.index.isin(df_test.index)].copy()
print(f"  ✓ Train: {len(df_train):,} | Test: {len(df_test):,}")

# Add enhanced features (WITHOUT ward target encoding - we'll predict ward first)
print("\n[3/8] Adding enhanced features...")
df_train = add_city_center_distance(df_train, use_true_coords=True)
df_test = add_city_center_distance(df_test, use_true_coords=True)
df_train = add_geocoder_features(df_train)
df_test = add_geocoder_features(df_test)
df_train = add_price_location_interactions(df_train)
df_test = add_price_location_interactions(df_test)
print(f"  ✓ Features added")

# Check number of unique wards
n_wards = df_train['ward'].nunique()
print(f"  → {n_wards} unique wards in training data")

# Prepare features (excluding ward from features for stage 1)
targets = ['latitude', 'longitude']
ward_col = 'ward'
exclude_cols = targets + [ward_col]
features = [col for col in df_train.columns if col not in exclude_cols]

X_train = df_train[features].copy()
y_train = df_train[targets]
ward_train = df_train[ward_col]

X_test = df_test[features].copy()
y_test = df_test[targets]
ward_test = df_test[ward_col]

# Preprocessing
for col in X_train.columns:
    if X_train[col].dtype.name == 'category':
        X_train[col] = X_train[col].astype(str)
        X_test[col] = X_test[col].astype(str)

categorical_cols = ['project_name', 'posted_by', 'street', 'commune', 'city', 'dist_to_center_bin']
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
# STAGE 1: WARD CLASSIFICATION
# ============================================================================

print("\n[4/8] Stage 1: Training ward classifier...")

# Load best params from Step 4
with open('results/step4_best_params.json', 'r') as f:
    best_params = json.load(f)

# Encode ward names as integers
from sklearn.preprocessing import LabelEncoder
ward_encoder = LabelEncoder()
ward_train_encoded = ward_encoder.fit_transform(ward_train)

# Handle unknown wards in test set
ward_test_encoded = []
unknown_ward_idx = len(ward_encoder.classes_)  # Use this for unknown wards
for ward in ward_test:
    if ward in ward_encoder.classes_:
        ward_test_encoded.append(ward_encoder.transform([ward])[0])
    else:
        ward_test_encoded.append(unknown_ward_idx)  # Mark as unknown
ward_test_encoded = np.array(ward_test_encoded)

ward_classifier = CatBoostClassifier(
    iterations=300,
    depth=best_params['depth'],
    learning_rate=best_params['learning_rate'],
    loss_function='MultiClass',
    cat_features=categorical_cols,
    verbose=False,
    random_state=42,
    thread_count=4
)

ward_classifier.fit(X_train, ward_train_encoded)

# Predict wards with confidence
ward_probs = ward_classifier.predict_proba(X_test)
ward_pred_encoded = np.argmax(ward_probs, axis=1)
ward_confidence = np.max(ward_probs, axis=1)

# Convert predictions back to ward names (handle unknown wards)
ward_pred_names = []
for idx in ward_pred_encoded:
    if idx < len(ward_encoder.classes_):
        ward_pred_names.append(ward_encoder.inverse_transform([idx])[0])
    else:
        ward_pred_names.append('unknown_ward')
ward_pred_names = np.array(ward_pred_names)

# Calculate accuracy (only on known wards in test set)
known_test_mask = ward_test_encoded != unknown_ward_idx
if known_test_mask.sum() > 0:
    ward_accuracy = (ward_pred_names[known_test_mask] == ward_test[known_test_mask]).sum() / known_test_mask.sum()
else:
    ward_accuracy = 0.0
high_conf_ratio = (ward_confidence > 0.7).sum() / len(ward_confidence)

print(f"  ✓ Ward classifier trained")
print(f"  → Ward accuracy: {ward_accuracy:.1%}")
print(f"  → High confidence (>0.7): {high_conf_ratio:.1%}")

# ============================================================================
# STAGE 2: WARD-SPECIFIC REGRESSORS
# ============================================================================

print("\n[5/8] Stage 2: Training ward-specific regressors...")

# Get wards with enough samples (min 20 for training)
ward_counts = df_train.groupby('ward').size()
valid_wards = ward_counts[ward_counts >= 20].index.tolist()

print(f"  → Training models for {len(valid_wards)} wards with ≥20 samples")

# Train ward-specific models
ward_models = {}
for ward in valid_wards:
    ward_mask = df_train['ward'] == ward
    if ward_mask.sum() < 20:
        continue
    
    X_ward = X_train[ward_mask]
    y_ward = y_train[ward_mask]
    
    # Train lat/lon models
    params = {
        'iterations': 200,
        'depth': best_params['depth'],
        'learning_rate': best_params['learning_rate'],
        'loss_function': 'RMSE',
        'cat_features': categorical_cols,
        'verbose': False,
        'random_state': 42,
        'thread_count': 4
    }
    
    model_lat = CatBoostRegressor(**params)
    model_lon = CatBoostRegressor(**params)
    
    model_lat.fit(X_ward, y_ward['latitude'])
    model_lon.fit(X_ward, y_ward['longitude'])
    
    ward_models[ward] = (model_lat, model_lon)

print(f"  ✓ {len(ward_models)} ward-specific models trained")

# ============================================================================
# TRAIN GLOBAL FALLBACK MODEL
# ============================================================================

print("\n[6/8] Training global fallback model...")

global_params = {
    **best_params,
    'loss_function': 'RMSE',
    'cat_features': categorical_cols,
    'verbose': False,
    'random_state': 42,
    'thread_count': 4
}

global_model_lat = CatBoostRegressor(**global_params)
global_model_lon = CatBoostRegressor(**global_params)

global_model_lat.fit(X_train, y_train['latitude'])
global_model_lon.fit(X_train, y_train['longitude'])

print(f"  ✓ Global fallback model trained")

# ============================================================================
# HIERARCHICAL PREDICTION
# ============================================================================

print("\n[7/8] Making hierarchical predictions on TEST set...")

predictions_test = []
ward_specific_count_test = 0
global_fallback_count_test = 0

for idx in range(len(X_test)):
    predicted_ward = ward_pred_names[idx]
    confidence = ward_confidence[idx]
    
    # Use ward-specific model if confidence is high and model exists
    if confidence > 0.7 and predicted_ward in ward_models:
        model_lat, model_lon = ward_models[predicted_ward]
        pred_lat = model_lat.predict(X_test.iloc[idx:idx+1])[0]
        pred_lon = model_lon.predict(X_test.iloc[idx:idx+1])[0]
        ward_specific_count_test += 1
    else:
        # Use global fallback
        pred_lat = global_model_lat.predict(X_test.iloc[idx:idx+1])[0]
        pred_lon = global_model_lon.predict(X_test.iloc[idx:idx+1])[0]
        global_fallback_count_test += 1
    
    predictions_test.append([pred_lat, pred_lon])

predictions_test = np.array(predictions_test)

print(f"  ✓ TEST predictions complete")
print(f"  → Ward-specific: {ward_specific_count_test} ({ward_specific_count_test/len(X_test):.1%})")
print(f"  → Global fallback: {global_fallback_count_test} ({global_fallback_count_test/len(X_test):.1%})")

# Calculate TEST metrics
distances_test = [haversine(true, pred, unit=Unit.KILOMETERS) 
                  for true, pred in zip(y_test.to_numpy(), predictions_test)]
mae_test = np.mean(distances_test)
rmse_test = np.sqrt(np.mean(np.square(distances_test)))
median_error_test = np.median(distances_test)

# Make hierarchical predictions on TRAIN set (to check overfitting)
print("\n  Making hierarchical predictions on TRAIN set...")
predictions_train = []
ward_specific_count_train = 0
global_fallback_count_train = 0

# Predict wards for training set  
# Use the same ward features (exclude ward column) as used for test set
X_train_ward_features = X_train.drop(columns=['ward']) if 'ward' in X_train.columns else X_train
ward_pred_train = ward_classifier.predict(X_train_ward_features)
ward_prob_train = ward_classifier.predict_proba(X_train_ward_features)
ward_confidence_train = np.max(ward_prob_train, axis=1)

# Convert predictions back to ward names with unknown handling
ward_pred_names_train = []
for pred_idx in ward_pred_train:
    if pred_idx == unknown_ward_idx:
        ward_pred_names_train.append('unknown')
    elif pred_idx in ward_encoder.classes_:
        ward_pred_names_train.append(ward_encoder.inverse_transform([pred_idx])[0])
    else:
        ward_pred_names_train.append('unknown')

for idx in range(len(X_train)):
    predicted_ward = ward_pred_names_train[idx]
    confidence = ward_confidence_train[idx]
    
    # Use ward-specific model if confidence is high and model exists
    if confidence > 0.7 and predicted_ward in ward_models:
        model_lat, model_lon = ward_models[predicted_ward]
        pred_lat = model_lat.predict(X_train.iloc[idx:idx+1])[0]
        pred_lon = model_lon.predict(X_train.iloc[idx:idx+1])[0]
        ward_specific_count_train += 1
    else:
        # Use global fallback
        pred_lat = global_model_lat.predict(X_train.iloc[idx:idx+1])[0]
        pred_lon = global_model_lon.predict(X_train.iloc[idx:idx+1])[0]
        global_fallback_count_train += 1
    
    predictions_train.append([pred_lat, pred_lon])

predictions_train = np.array(predictions_train)

# Calculate TRAIN metrics
distances_train = [haversine(true, pred, unit=Unit.KILOMETERS) 
                   for true, pred in zip(y_train.to_numpy(), predictions_train)]
mae_train = np.mean(distances_train)
rmse_train = np.sqrt(np.mean(np.square(distances_train)))
median_error_train = np.median(distances_train)

# Calculate train-test gap
train_test_gap = ((mae_train - mae_test) / mae_test) * 100

print(f"  ✓ TRAIN predictions complete")
print(f"  → Train MAE: {mae_train:.2f} km | Test MAE: {mae_test:.2f} km")

# Also calculate global-only for comparison
global_only_preds = np.column_stack([
    global_model_lat.predict(X_test),
    global_model_lon.predict(X_test)
])
global_distances = [haversine(true, pred, unit=Unit.KILOMETERS) 
                    for true, pred in zip(y_test.to_numpy(), global_only_preds)]
global_mae = np.mean(global_distances)

# ============================================================================
# SAVE RESULTS
# ============================================================================

print("\n[8/8] Saving results...")

elapsed_time = time.time() - start_time

# Baselines for comparison
step3_mae = 1.74
step4_mae = 1.41

results_text = f"""STEP 7: HIERARCHICAL PREDICTION RESULTS
{'='*70}

Training Data: {len(X_train):,} samples
Test Data: {len(X_test):,} samples
Features: {len(features)}
Unique Wards: {n_wards}

HIERARCHICAL APPROACH:
{'-'*70}
Stage 1: Ward Classification
  - Model: CatBoost Classifier (MultiClass)
  - Accuracy: {ward_accuracy:.1%}
  - High confidence predictions (>0.7): {high_conf_ratio:.1%}

Stage 2: Ward-Specific Regressors
  - Trained models: {len(ward_models)} wards
  - Minimum samples per ward: 20
  - Fallback: Global model for low-confidence/unseen wards

Prediction Strategy:
  - If ward confidence > 0.7 AND ward model exists → Use ward-specific
  - Otherwise → Use global fallback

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

TEST SET BREAKDOWN:
{'-'*70}
Ward-specific predictions:    {ward_specific_count_test} ({ward_specific_count_test/len(X_test):.1%})
Global fallback predictions:  {global_fallback_count_test} ({global_fallback_count_test/len(X_test):.1%})

COMPARISON:
{'-'*70}
Step 3 (Ensemble):            {step3_mae:.2f} km
Step 4 (Optimized):           {step4_mae:.2f} km
Step 7 (Hierarchical):        {mae_test:.2f} km
Global-only (baseline):       {global_mae:.2f} km

Improvement from Step 4:      {step4_mae - mae_test:+.2f} km ({((step4_mae - mae_test) / step4_mae * 100):+.1f}%)
Hierarchical vs Global-only:  {global_mae - mae_test:+.2f} km ({((global_mae - mae_test) / global_mae * 100):+.1f}%)

Runtime: {elapsed_time:.1f}s
"""

results_file = 'results/step7_hierarchical.txt'
with open(results_file, 'w') as f:
    f.write(results_text)

print(results_text)
print(f"✓ Results saved to {results_file}")

print("\n" + "="*70)
print("STEP 7 COMPLETE!")
print("="*70)

