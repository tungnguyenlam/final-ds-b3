#!/usr/bin/env python3
"""
Experiment 3: External Data Integration
Try to beat 1.41 km MAE using OSM landmarks and proximity features.
"""

import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from haversine import haversine, Unit
from scipy.spatial import cKDTree
import json
import time
import warnings
warnings.filterwarnings('ignore')

print("\n" + "="*70)
print("EXPERIMENT 3: EXTERNAL DATA INTEGRATION")
print("="*70 + "\n")

start_time = time.time()

# ============================================================================
# FEATURE ENGINEERING FUNCTIONS
# ============================================================================

CITY_CENTER_LAT = 21.0280
CITY_CENTER_LON = 105.8522

def add_city_center_distance(df, use_true_coords=True):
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
# EXTERNAL DATA FEATURES
# ============================================================================

def add_osm_proximity_features(df, use_true_coords=True):
    """Add proximity features from OSM data"""
    
    print("  → Loading OSM data...")
    
    # Load OSM data
    try:
        amenities = pd.read_parquet('features_from_hanoi_map/amenity.parquet')
        leisure = pd.read_parquet('features_from_hanoi_map/leisure.parquet')
        highways = pd.read_parquet('features_from_hanoi_map/highway.parquet')
        tourism = pd.read_parquet('features_from_hanoi_map/tourism.parquet')
        
        # Extract lat/lon from geometry column and remove NaN
        for osm_df in [amenities, leisure, highways, tourism]:
            if 'geometry' in osm_df.columns:
                osm_df['lat'] = osm_df['geometry'].apply(lambda x: x.y if hasattr(x, 'y') else None)
                osm_df['lon'] = osm_df['geometry'].apply(lambda x: x.x if hasattr(x, 'x') else None)
        
        # Remove rows with NaN coordinates
        amenities = amenities.dropna(subset=['lat', 'lon'])
        leisure = leisure.dropna(subset=['lat', 'lon'])
        highways = highways.dropna(subset=['lat', 'lon'])
        tourism = tourism.dropna(subset=['lat', 'lon'])
        
        print(f"    ✓ Loaded OSM data: {len(amenities)} amenities, {len(leisure)} leisure, {len(highways)} highways, {len(tourism)} tourism")
    except Exception as e:
        print(f"    ⚠️  Error loading OSM data: {e}")
        return df
    
    # Determine which coordinates to use
    if use_true_coords and 'latitude' in df.columns:
        listing_coords = df[['latitude', 'longitude']].values
    else:
        df['geocoded_lat'] = (df['arcgis_lat'] + df['nominatim_lat']) / 2
        df['geocoded_lon'] = (df['arcgis_lon'] + df['nominatim_lon']) / 2
        listing_coords = df[['geocoded_lat', 'geocoded_lon']].values
    
    # 1. Distance to nearest school
    print("  → Calculating distance to nearest school...")
    schools = amenities[amenities['amenity'] == 'school']
    if len(schools) > 0:
        school_tree = cKDTree(schools[['lat', 'lon']].values)
        distances, _ = school_tree.query(listing_coords, k=1)
        df['dist_nearest_school_deg'] = distances
        df['dist_nearest_school_km'] = distances * 111  # Rough conversion
    else:
        df['dist_nearest_school_km'] = 999
    
    # 2. Distance to nearest hospital
    print("  → Calculating distance to nearest hospital...")
    hospitals = amenities[amenities['amenity'].isin(['hospital', 'clinic'])]
    if len(hospitals) > 0:
        hospital_tree = cKDTree(hospitals[['lat', 'lon']].values)
        distances, _ = hospital_tree.query(listing_coords, k=1)
        df['dist_nearest_hospital_km'] = distances * 111
    else:
        df['dist_nearest_hospital_km'] = 999
    
    # 3. Distance to nearest park
    print("  → Calculating distance to nearest park...")
    parks = leisure[leisure['leisure'].isin(['park', 'garden', 'playground'])]
    if len(parks) > 0:
        park_tree = cKDTree(parks[['lat', 'lon']].values)
        distances, _ = park_tree.query(listing_coords, k=1)
        df['dist_nearest_park_km'] = distances * 111
    else:
        df['dist_nearest_park_km'] = 999
    
    # 4. Count amenities within 500m (~0.0045 degrees)
    print("  → Counting nearby amenities...")
    if len(amenities) > 0:
        amenity_tree = cKDTree(amenities[['lat', 'lon']].values)
        counts = amenity_tree.query_ball_point(listing_coords, r=0.0045)
        df['amenity_count_500m'] = [len(c) for c in counts]
    else:
        df['amenity_count_500m'] = 0
    
    # 5. Highway connectivity (major roads nearby)
    print("  → Calculating highway connectivity...")
    major_highways = highways[highways['highway'].isin(['primary', 'secondary', 'trunk'])]
    if len(major_highways) > 0:
        highway_tree = cKDTree(major_highways[['lat', 'lon']].values)
        distances, _ = highway_tree.query(listing_coords, k=1)
        df['dist_nearest_major_road_km'] = distances * 111
        # Connectivity score (higher is better)
        df['highway_connectivity'] = 1.0 / (1.0 + df['dist_nearest_major_road_km'])
    else:
        df['dist_nearest_major_road_km'] = 999
        df['highway_connectivity'] = 0
    
    # 6. Tourism score (nearby tourist attractions)
    print("  → Calculating tourism score...")
    if len(tourism) > 0:
        tourism_tree = cKDTree(tourism[['lat', 'lon']].values)
        distances, _ = tourism_tree.query(listing_coords, k=1)
        df['dist_nearest_tourism_km'] = distances * 111
        counts = tourism_tree.query_ball_point(listing_coords, r=0.009)  # 1km
        df['tourism_count_1km'] = [len(c) for c in counts]
    else:
        df['dist_nearest_tourism_km'] = 999
        df['tourism_count_1km'] = 0
    
    # 7. Composite accessibility score
    df['accessibility_score'] = (
        (1.0 / (1.0 + df['dist_nearest_school_km'])) +
        (1.0 / (1.0 + df['dist_nearest_hospital_km'])) +
        (1.0 / (1.0 + df['dist_nearest_park_km'])) +
        df['highway_connectivity']
    ) / 4.0
    
    print(f"  ✓ Added 12 OSM proximity features")
    
    return df

# ============================================================================
# LOAD AND PREPARE DATA
# ============================================================================

print("[1/6] Loading data...")
has_coordinate_df = pd.read_csv('data/has_coordinate_df_with_gdf_features.csv')
df_test = has_coordinate_df.sample(500, random_state=42).copy()
df_train = has_coordinate_df[~has_coordinate_df.index.isin(df_test.index)].copy()
print(f"  ✓ Train: {len(df_train):,} | Test: {len(df_test):,}")

# Add baseline features
print("\n[2/6] Engineering baseline features...")
df_train = add_city_center_distance(df_train, use_true_coords=True)
df_test = add_city_center_distance(df_test, use_true_coords=True)
df_train = add_geocoder_features(df_train)
df_test = add_geocoder_features(df_test)
df_train = add_price_location_interactions(df_train)
df_test = add_price_location_interactions(df_test)
df_train, df_test = add_ward_target_encoding(df_train, df_test)
print(f"  ✓ Baseline features added")

# Add external data features
print("\n[3/6] Adding OSM proximity features...")
df_train = add_osm_proximity_features(df_train, use_true_coords=True)
df_test = add_osm_proximity_features(df_test, use_true_coords=True)

targets = ['latitude', 'longitude']
features = [col for col in df_train.columns if col not in targets]

X_train = df_train[features].copy()
y_train = df_train[targets]
X_test = df_test[features].copy()
y_test = df_test[targets]

# Preprocess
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

print(f"  ✓ Preprocessed {len(features)} features (12 new OSM features)")

# ============================================================================
# TRAIN BASELINE MODEL (for comparison)
# ============================================================================

print("\n[4/6] Training baseline model (without OSM features)...")
with open('results/step4_best_params.json', 'r') as f:
    best_params = json.load(f)

# Remove OSM features for baseline
osm_features = ['dist_nearest_school_km', 'dist_nearest_hospital_km', 'dist_nearest_park_km',
                'amenity_count_500m', 'dist_nearest_major_road_km', 'highway_connectivity',
                'dist_nearest_tourism_km', 'tourism_count_1km', 'accessibility_score',
                'dist_nearest_school_deg']

X_train_baseline = X_train.drop(columns=[f for f in osm_features if f in X_train.columns])
X_test_baseline = X_test.drop(columns=[f for f in osm_features if f in X_test.columns])

params = {
    **best_params,
    'loss_function': 'RMSE',
    'cat_features': categorical_cols,
    'verbose': False,
    'random_state': 42,
    'thread_count': 4
}

model_lat_baseline = CatBoostRegressor(**params)
model_lon_baseline = CatBoostRegressor(**params)

model_lat_baseline.fit(X_train_baseline, y_train['latitude'])
model_lon_baseline.fit(X_train_baseline, y_train['longitude'])

pred_lat_baseline = model_lat_baseline.predict(X_test_baseline)
pred_lon_baseline = model_lon_baseline.predict(X_test_baseline)
predictions_baseline = np.column_stack([pred_lat_baseline, pred_lon_baseline])

distances_baseline = [haversine(true, pred, unit=Unit.KILOMETERS) 
                      for true, pred in zip(y_test.to_numpy(), predictions_baseline)]
mae_baseline = np.mean(distances_baseline)
rmse_baseline = np.sqrt(np.mean(np.square(distances_baseline)))

print(f"  ✓ Baseline MAE: {mae_baseline:.2f} km")

# ============================================================================
# TRAIN ENHANCED MODEL (with OSM features)
# ============================================================================

print("\n[5/6] Training enhanced model (with OSM features)...")

model_lat_enhanced = CatBoostRegressor(**params)
model_lon_enhanced = CatBoostRegressor(**params)

model_lat_enhanced.fit(X_train, y_train['latitude'])
model_lon_enhanced.fit(X_train, y_train['longitude'])

pred_lat_enhanced = model_lat_enhanced.predict(X_test)
pred_lon_enhanced = model_lon_enhanced.predict(X_test)
predictions_enhanced = np.column_stack([pred_lat_enhanced, pred_lon_enhanced])

distances_enhanced = [haversine(true, pred, unit=Unit.KILOMETERS) 
                      for true, pred in zip(y_test.to_numpy(), predictions_enhanced)]
mae_enhanced = np.mean(distances_enhanced)
rmse_enhanced = np.sqrt(np.mean(np.square(distances_enhanced)))
median_enhanced = np.median(distances_enhanced)

print(f"  ✓ Enhanced MAE: {mae_enhanced:.2f} km")

# ============================================================================
# ANALYZE FEATURE IMPORTANCE
# ============================================================================

print("\n[6/6] Analyzing OSM feature importance...")

feature_importance_lat = pd.DataFrame({
    'feature': X_train.columns,
    'importance': model_lat_enhanced.feature_importances_
}).sort_values('importance', ascending=False)

osm_feature_importance = feature_importance_lat[feature_importance_lat['feature'].isin(osm_features)]
print(f"\n  OSM Feature Importance (Top 5):")
for idx, row in osm_feature_importance.head(5).iterrows():
    print(f"    {row['feature']:30s}  {row['importance']:.2f}")

# ============================================================================
# SAVE RESULTS
# ============================================================================

elapsed_time = time.time() - start_time

improvement = mae_baseline - mae_enhanced
improvement_pct = (improvement / mae_baseline) * 100

results_text = f"""EXPERIMENT 3: EXTERNAL DATA INTEGRATION RESULTS
{'='*70}

Training Data: {len(X_train):,} samples
Test Data: {len(X_test):,} samples
Baseline Features: {len(X_train_baseline.columns)}
Enhanced Features: {len(X_train.columns)} (+{len(osm_features)} OSM features)

OSM FEATURES ADDED:
{'-'*70}
1. dist_nearest_school_km - Distance to nearest school
2. dist_nearest_hospital_km - Distance to nearest hospital/clinic
3. dist_nearest_park_km - Distance to nearest park/garden
4. amenity_count_500m - Count of amenities within 500m
5. dist_nearest_major_road_km - Distance to major highway
6. highway_connectivity - Inverse distance to major road
7. dist_nearest_tourism_km - Distance to tourist attraction
8. tourism_count_1km - Tourist spots within 1km
9. accessibility_score - Composite accessibility metric

PERFORMANCE COMPARISON:
{'-'*70}
Baseline (without OSM):
  MAE:    {mae_baseline:.2f} km
  RMSE:   {rmse_baseline:.2f} km

Enhanced (with OSM):
  MAE:    {mae_enhanced:.2f} km
  RMSE:   {rmse_enhanced:.2f} km
  Median: {median_enhanced:.2f} km

Improvement: {improvement:+.2f} km ({improvement_pct:+.1f}%)

OSM FEATURE IMPORTANCE:
{'-'*70}
"""

for idx, row in osm_feature_importance.head().iterrows():
    results_text += f"{row['feature']:35s}  {row['importance']:.4f}\n"

results_text += f"""
KEY INSIGHTS:
{'-'*70}
1. OSM proximity features {'improved' if improvement > 0 else 'did not improve'} predictions
2. Most important OSM features: {', '.join(osm_feature_importance.head(3)['feature'].tolist())}
3. Accessibility score captures composite urban amenity access
4. {'Worth keeping' if improvement > 0.05 else 'Marginal benefit'} for production model

RECOMMENDATION:
{'-'*70}
{'✅ Include OSM features in production (meaningful improvement)' if improvement > 0.05 else '⚠️  OSM features provide minimal benefit (< 0.05 km improvement)'}

Runtime: {elapsed_time:.1f}s
"""

with open('results/exp3_external_data.txt', 'w') as f:
    f.write(results_text)

print(results_text)

print("\n" + "="*70)
print("EXPERIMENT 3 COMPLETE!")
print("="*70)
print(f"\nBaseline MAE: {mae_baseline:.2f} km")
print(f"Enhanced MAE: {mae_enhanced:.2f} km")
print(f"Improvement: {improvement:+.2f} km ({improvement_pct:+.1f}%)")

