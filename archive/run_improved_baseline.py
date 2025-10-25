#!/usr/bin/env python3
"""
Run improved CatBoost baseline with enhanced features
Expected: 2.39 km → 1.5-2.0 km MAE
"""

import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from sklearn.multioutput import MultiOutputRegressor
from haversine import haversine, Unit
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("IMPROVED CATBOOST BASELINE WITH ENHANCED FEATURES")
print("="*70)

# ============================================================================
# STEP 1: Load Data
# ============================================================================
print("\n[Step 1/5] Loading data...")

# Load geocoded data
has_coordinate_df = pd.read_csv('data/has_coordinate_df_with_gdf_features.csv')
print(f"  ✓ Loaded {len(has_coordinate_df):,} samples with coordinates")

# ============================================================================
# STEP 2: Enhanced Feature Engineering
# ============================================================================
print("\n[Step 2/5] Adding enhanced features...")

# Hanoi city center (Hoan Kiem Lake)
CITY_CENTER_LAT = 21.0280
CITY_CENTER_LON = 105.8522

def add_city_center_distance(df, use_true_coords=True):
    """Add distance to Hanoi city center - captures centrality"""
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
    """Geocoder ensemble - use both geocoders as features"""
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
    """Price patterns reveal location (expensive=central)"""
    df['total_value_indicator'] = df['price_per_m2'] * df['area']
    df['log_area'] = np.log1p(df['area'])
    df['log_price_per_m2'] = np.log1p(df['price_per_m2'])
    df['price_percentile'] = df['price_per_m2'].rank(pct=True)
    return df

def add_ward_target_encoding(train_df, test_df):
    """Ward centroids - strong geographic signal"""
    ward_stats = train_df.groupby('ward').agg({
        'latitude': ['mean', 'std', 'count'],
        'longitude': ['mean', 'std']
    })
    ward_stats.columns = ['ward_mean_lat', 'ward_std_lat', 'ward_sample_count',
                          'ward_mean_lon', 'ward_std_lon']
    ward_stats.reset_index(inplace=True)
    
    train_df = train_df.merge(ward_stats, on='ward', how='left')
    test_df = test_df.merge(ward_stats, on='ward', how='left')
    
    for df in [train_df, test_df]:
        df['ward_mean_lat'].fillna(train_df['latitude'].mean(), inplace=True)
        df['ward_mean_lon'].fillna(train_df['longitude'].mean(), inplace=True)
        df['ward_std_lat'].fillna(0.01, inplace=True)
        df['ward_std_lon'].fillna(0.01, inplace=True)
        df['ward_sample_count'].fillna(1, inplace=True)
    
    return train_df, test_df

# Create train/test split
df_test = has_coordinate_df.sample(500, random_state=42).copy()
df_train = has_coordinate_df[~has_coordinate_df.index.isin(df_test.index)].copy()

print(f"  ✓ Train: {len(df_train):,} | Test: {len(df_test):,}")

# Apply enhanced features
print("  → Adding city center distance...")
df_train = add_city_center_distance(df_train, use_true_coords=True)
df_test = add_city_center_distance(df_test, use_true_coords=True)

print("  → Adding geocoder ensemble features...")
df_train = add_geocoder_features(df_train)
df_test = add_geocoder_features(df_test)

print("  → Adding price-location interactions...")
df_train = add_price_location_interactions(df_train)
df_test = add_price_location_interactions(df_test)

print("  → Adding ward target encoding...")
df_train, df_test = add_ward_target_encoding(df_train, df_test)

# ============================================================================
# STEP 3: Prepare Features
# ============================================================================
print("\n[Step 3/5] Preparing features...")

targets = ['latitude', 'longitude']
features = [col for col in df_train.columns if col not in targets]

X_train = df_train[features]
y_train = df_train[targets]
X_test = df_test[features]
y_test = df_test[targets]

print(f"  ✓ Feature count: {len(features)}")
print(f"  ✓ New features: dist_to_center, dist_to_center_bin, geocoded_lat/lon_avg,")
print(f"                  geocoder_agreement, total_value_indicator, log_area,")
print(f"                  log_price_per_m2, price_percentile, ward_mean/std_lat/lon")

# ============================================================================
# STEP 4: Preprocess for CatBoost
# ============================================================================
print("\n[Step 4/5] Preprocessing for CatBoost...")

X_train_cat = X_train.copy()
X_test_cat = X_test.copy()

# Convert categories to strings
for col in X_train_cat.columns:
    if X_train_cat[col].dtype.name == 'category':
        X_train_cat[col] = X_train_cat[col].astype(str)
        X_test_cat[col] = X_test_cat[col].astype(str)

# Identify categorical columns
categorical_cols = ['project_name', 'posted_by', 'street', 'commune', 'ward', 'city', 'dist_to_center_bin']
categorical_cols = [col for col in categorical_cols if col in X_train_cat.columns]

# Fill NaNs in categorical columns
for col in categorical_cols:
    X_train_cat[col] = X_train_cat[col].fillna('unknown')
    X_test_cat[col] = X_test_cat[col].fillna('unknown')

# Fill NaNs in numeric columns
for col in X_train_cat.columns:
    if col not in categorical_cols and X_train_cat[col].dtype in ['float64', 'int64']:
        median_val = X_train_cat[col].median()
        X_train_cat[col] = X_train_cat[col].fillna(median_val)
        X_test_cat[col] = X_test_cat[col].fillna(median_val)

print(f"  ✓ Categorical features: {len(categorical_cols)}")
print(f"  ✓ Numeric features: {len(features) - len(categorical_cols)}")

# ============================================================================
# STEP 5: Train and Evaluate
# ============================================================================
print("\n[Step 5/5] Training CatBoost with enhanced features...")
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
print("\n  Training latitude predictor...")
multi_output_model.fit(X_train_cat, y_train)

print("\n  Making predictions...")
y_predict = multi_output_model.predict(X_test_cat)

# Calculate metrics
distances = [haversine(true, pred, unit=Unit.KILOMETERS) 
             for true, pred in zip(y_test.to_numpy(), y_predict)]
mae = np.mean(distances)
rmse = np.sqrt(np.mean(np.square(distances)))
median_error = np.median(distances)

# ============================================================================
# RESULTS
# ============================================================================
print("\n" + "="*70)
print("RESULTS")
print("="*70)
print(f"\n  📊 Performance Metrics:")
print(f"     • MAE:          {mae:.2f} km")
print(f"     • RMSE:         {rmse:.2f} km")
print(f"     • Median Error: {median_error:.2f} km")

print(f"\n  📈 Improvement vs Baseline:")
baseline_mae = 2.39
improvement = baseline_mae - mae
improvement_pct = (improvement / baseline_mae) * 100
print(f"     • Baseline MAE:  {baseline_mae:.2f} km")
print(f"     • Current MAE:   {mae:.2f} km")
print(f"     • Improvement:   {improvement:+.2f} km ({improvement_pct:+.1f}%)")

if mae < 2.0:
    print(f"\n  ✅ SUCCESS! Target MAE < 2.0 km achieved!")
elif mae < 2.2:
    print(f"\n  ✓ Good progress! Close to target MAE < 2.0 km")
else:
    print(f"\n  → Need more improvements to reach target MAE < 2.0 km")

print("\n" + "="*70)
print("Next steps: See NEXT_STEPS.md for GNN fixes and ensemble methods")
print("="*70)

