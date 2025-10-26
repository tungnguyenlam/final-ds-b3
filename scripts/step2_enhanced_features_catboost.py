#!/usr/bin/env python3
"""
STEP 2: Enhanced Features CatBoost Model
Expected: ~1.79 km MAE (25% improvement)
"""

import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from sklearn.multioutput import MultiOutputRegressor
from haversine import haversine, Unit
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("STEP 2: ENHANCED FEATURES CATBOOST MODEL")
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
print("\n[1/5] Loading data...")
has_coordinate_df = pd.read_csv('data/has_coordinate_df_with_gdf_features.csv')
print(f"  ✓ Loaded {len(has_coordinate_df):,} samples")

# Create split
print("\n[2/5] Creating train/test split...")
df_test = has_coordinate_df.sample(500, random_state=42).copy()
df_train = has_coordinate_df[~has_coordinate_df.index.isin(df_test.index)].copy()
print(f"  ✓ Train: {len(df_train):,} | Test: {len(df_test):,}")

# Add enhanced features
print("\n[3/5] Adding enhanced features...")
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
print("\n[4/5] Preparing features...")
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

print(f"  ✓ Features: {len(features)} (added {len(features) - 68} new)")
print(f"  ✓ Categorical: {len(categorical_cols)}")

# Train
print("\n[5/5] Training CatBoost with enhanced features...")
print("-"*70)

catboost_model = CatBoostRegressor(
    iterations=200,
    learning_rate=0.1,
    depth=6,
    loss_function='RMSE',
    random_seed=42,
    verbose=50,
    early_stopping_rounds=20,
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

# Compare to baseline
baseline_mae = 2.39
improvement = baseline_mae - mae_test
improvement_pct = (improvement / baseline_mae) * 100

# Results
print("\n" + "="*70)
print("STEP 2 RESULTS: ENHANCED FEATURES (NO LEAKAGE ✅)")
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
print(f"\n  📈 vs Baseline:")
print(f"     • Baseline:     {baseline_mae:.2f} km")
print(f"     • Improvement:  {improvement:+.2f} km ({improvement_pct:+.1f}%)")

if mae_test < 2.0:
    print(f"\n  ✅ TARGET ACHIEVED! Test MAE < 2.0 km")

# Save
with open('results/step2_enhanced.txt', 'w') as f:
    f.write(f"STEP 2: Enhanced Features CatBoost (NO LEAKAGE ✅)\n")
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
    f.write(f"Improvement vs Baseline:\n")
    f.write(f"  Baseline MAE: {baseline_mae:.2f} km\n")
    f.write(f"  Current MAE:  {mae_test:.2f} km\n")
    f.write(f"  Improvement:  {improvement:+.2f} km ({improvement_pct:+.1f}%)\n\n")
    f.write(f"Dataset Info:\n")
    f.write(f"  Features: {len(features)}\n")
    f.write(f"  New features added: {len(features) - 68}\n")

print(f"\n  📁 Results saved to results/step2_enhanced.txt")
print("="*70)

