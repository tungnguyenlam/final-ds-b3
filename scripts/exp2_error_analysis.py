#!/usr/bin/env python3
"""
Experiment 2: Error Analysis
Identify which properties/wards are hardest to predict.
"""

import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from haversine import haversine, Unit
import json
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

print("\n" + "="*70)
print("EXPERIMENT 2: ERROR ANALYSIS")
print("="*70 + "\n")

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
# LOAD AND PREPARE DATA
# ============================================================================

print("[1/7] Loading data...")
has_coordinate_df = pd.read_csv('data/has_coordinate_df_with_gdf_features.csv')
df_test = has_coordinate_df.sample(500, random_state=42).copy()
df_train = has_coordinate_df[~has_coordinate_df.index.isin(df_test.index)].copy()
print(f"  ✓ Train: {len(df_train):,} | Test: {len(df_test):,}")

# Add features
print("\n[2/7] Engineering features...")
df_train = add_city_center_distance(df_train, use_true_coords=True)
df_test = add_city_center_distance(df_test, use_true_coords=True)
df_train = add_geocoder_features(df_train)
df_test = add_geocoder_features(df_test)
df_train = add_price_location_interactions(df_train)
df_test = add_price_location_interactions(df_test)
df_train, df_test = add_ward_target_encoding(df_train, df_test)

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

print(f"  ✓ Preprocessed {len(features)} features")

# ============================================================================
# TRAIN MODEL AND GET PREDICTIONS
# ============================================================================

print("\n[3/7] Training model...")
with open('results/step4_best_params.json', 'r') as f:
    best_params = json.load(f)

params = {
    **best_params,
    'loss_function': 'RMSE',
    'cat_features': categorical_cols,
    'verbose': False,
    'random_state': 42,
    'thread_count': 4
}

model_lat = CatBoostRegressor(**params)
model_lon = CatBoostRegressor(**params)

model_lat.fit(X_train, y_train['latitude'])
model_lon.fit(X_train, y_train['longitude'])

pred_lat = model_lat.predict(X_test)
pred_lon = model_lon.predict(X_test)
predictions = np.column_stack([pred_lat, pred_lon])

print(f"  ✓ Model trained and predictions generated")

# ============================================================================
# CALCULATE ERRORS
# ============================================================================

print("\n[4/7] Calculating prediction errors...")

# Calculate Haversine distance errors
errors = []
for true, pred in zip(y_test.to_numpy(), predictions):
    error_km = haversine(tuple(true), tuple(pred), unit=Unit.KILOMETERS)
    errors.append(error_km)

df_test['error_km'] = errors
df_test['pred_lat'] = pred_lat
df_test['pred_lon'] = pred_lon

mae = np.mean(errors)
rmse = np.sqrt(np.mean(np.square(errors)))
median_error = np.median(errors)

print(f"  ✓ Overall MAE: {mae:.2f} km")
print(f"  ✓ Overall RMSE: {rmse:.2f} km")
print(f"  ✓ Median Error: {median_error:.2f} km")

# ============================================================================
# SEGMENT ANALYSIS
# ============================================================================

print("\n[5/7] Performing segment analysis...")

# 1. By ward
print("  → Analyzing by ward...")
ward_errors = df_test.groupby('ward')['error_km'].agg(['mean', 'std', 'count', 'median'])
ward_errors = ward_errors.sort_values('mean', ascending=False)
ward_errors.to_csv('analysis/error_analysis/error_by_ward.csv')
print(f"    ✓ Top 5 hardest wards: {', '.join(ward_errors.head(5).index.tolist())}")

# 2. By price range
print("  → Analyzing by price range...")
df_test['price_quartile'] = pd.qcut(df_test['price_per_m2'], q=4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
price_errors = df_test.groupby('price_quartile')['error_km'].agg(['mean', 'std', 'count', 'median'])
price_errors.to_csv('analysis/error_analysis/error_by_price.csv')
print(f"    ✓ Price range analysis complete")

# 3. By distance to center
print("  → Analyzing by distance to center...")
location_errors = df_test.groupby('dist_to_center_bin')['error_km'].agg(['mean', 'std', 'count', 'median'])
location_errors.to_csv('analysis/error_analysis/error_by_location.csv')
print(f"    ✓ Location analysis complete")

# 4. By geocoder agreement
print("  → Analyzing by geocoder quality...")
df_test['geocoder_quality'] = pd.cut(df_test['geocoder_discrepancy'], 
                                      bins=[0, 0.5, 1.0, 2.0, 100],
                                      labels=['Excellent', 'Good', 'Fair', 'Poor'])
geocoder_errors = df_test.groupby('geocoder_quality')['error_km'].agg(['mean', 'std', 'count', 'median'])
geocoder_errors.to_csv('analysis/error_analysis/error_by_geocoder.csv')
print(f"    ✓ Geocoder quality analysis complete")

# ============================================================================
# GENERATE VISUALIZATIONS
# ============================================================================

print("\n[6/7] Generating visualizations...")

# 1. Error distribution
print("  → Creating error distribution plot...")
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.hist(errors, bins=50, edgecolor='black', alpha=0.7)
plt.axvline(mae, color='red', linestyle='--', label=f'MAE: {mae:.2f} km')
plt.axvline(median_error, color='green', linestyle='--', label=f'Median: {median_error:.2f} km')
plt.xlabel('Prediction Error (km)')
plt.ylabel('Frequency')
plt.title('Error Distribution')
plt.legend()

plt.subplot(1, 2, 2)
plt.boxplot([df_test[df_test['price_quartile'] == q]['error_km'].values for q in ['Q1', 'Q2', 'Q3', 'Q4']],
            labels=['Q1 (Cheap)', 'Q2', 'Q3', 'Q4 (Expensive)'])
plt.ylabel('Prediction Error (km)')
plt.title('Error by Price Quartile')
plt.tight_layout()
plt.savefig('analysis/error_analysis/error_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("    ✓ Saved: error_distribution.png")

# 2. Ward-level heatmap
print("  → Creating ward error heatmap...")
plt.figure(figsize=(14, 8))
top_wards = ward_errors.head(20)
sns.barplot(data=top_wards.reset_index(), y='ward', x='mean', palette='YlOrRd')
plt.xlabel('Mean Absolute Error (km)')
plt.ylabel('Ward')
plt.title('Top 20 Wards by Prediction Error')
plt.tight_layout()
plt.savefig('analysis/error_analysis/ward_errors.png', dpi=150, bbox_inches='tight')
plt.close()
print("    ✓ Saved: ward_errors.png")

# 3. Location vs Error scatter
print("  → Creating location scatter plot...")
plt.figure(figsize=(10, 8))
scatter = plt.scatter(df_test['longitude'], df_test['latitude'], 
                     c=df_test['error_km'], cmap='YlOrRd', 
                     alpha=0.6, s=50)
plt.colorbar(scatter, label='Prediction Error (km)')
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.title('Prediction Errors by Location')
plt.tight_layout()
plt.savefig('analysis/error_analysis/error_map.png', dpi=150, bbox_inches='tight')
plt.close()
print("    ✓ Saved: error_map.png")

# 4. Geocoder quality vs Error
print("  → Creating geocoder quality plot...")
plt.figure(figsize=(10, 6))
sns.boxplot(data=df_test, x='geocoder_quality', y='error_km', palette='Blues')
plt.xlabel('Geocoder Agreement Quality')
plt.ylabel('Prediction Error (km)')
plt.title('Prediction Error vs Geocoder Quality')
plt.tight_layout()
plt.savefig('analysis/error_analysis/geocoder_quality.png', dpi=150, bbox_inches='tight')
plt.close()
print("    ✓ Saved: geocoder_quality.png")

# ============================================================================
# IDENTIFY WORST PREDICTIONS
# ============================================================================

print("\n[7/7] Identifying worst predictions...")

worst_50 = df_test.nlargest(50, 'error_km')[['ward', 'price_per_m2', 'area', 'dist_to_center', 
                                              'geocoder_discrepancy', 'latitude', 'longitude',
                                              'pred_lat', 'pred_lon', 'error_km']]
worst_50.to_csv('analysis/error_analysis/worst_50_predictions.csv', index=False)
print(f"  ✓ Saved worst 50 predictions")

# ============================================================================
# GENERATE SUMMARY REPORT
# ============================================================================

report = f"""EXPERIMENT 2: ERROR ANALYSIS
{'='*70}

Overall Performance:
  MAE:    {mae:.2f} km
  RMSE:   {rmse:.2f} km
  Median: {median_error:.2f} km

ERROR BY WARD (Top 5 Hardest):
{'-'*70}
"""

for idx, row in ward_errors.head(5).iterrows():
    report += f"{idx:30s}  {row['mean']:.2f} km (±{row['std']:.2f}, n={int(row['count'])})\n"

report += f"""
ERROR BY PRICE RANGE:
{'-'*70}
"""
for idx, row in price_errors.iterrows():
    report += f"{idx:10s}  {row['mean']:.2f} km (±{row['std']:.2f}, n={int(row['count'])})\n"

report += f"""
ERROR BY DISTANCE TO CENTER:
{'-'*70}
"""
for idx, row in location_errors.iterrows():
    report += f"{idx:15s}  {row['mean']:.2f} km (±{row['std']:.2f}, n={int(row['count'])})\n"

report += f"""
ERROR BY GEOCODER QUALITY:
{'-'*70}
"""
for idx, row in geocoder_errors.iterrows():
    report += f"{idx:15s}  {row['mean']:.2f} km (±{row['std']:.2f}, n={int(row['count'])})\n"

report += f"""
KEY INSIGHTS:
{'-'*70}
1. Ward variation: {ward_errors['mean'].min():.2f} - {ward_errors['mean'].max():.2f} km
2. Price impact: {price_errors.loc['Q1', 'mean']:.2f} km (cheap) vs {price_errors.loc['Q4', 'mean']:.2f} km (expensive)
3. Location impact: Central areas ({location_errors.iloc[0]['mean']:.2f} km) vs suburbs ({location_errors.iloc[-1]['mean']:.2f} km)
4. Geocoder quality matters: {geocoder_errors.iloc[0]['mean']:.2f} km (excellent) vs {geocoder_errors.iloc[-1]['mean']:.2f} km (poor)

RECOMMENDATIONS:
{'-'*70}
- Focus improvement efforts on high-error wards
- Consider separate models for different price segments
- Improve geocoding quality for poorly-geocoded properties
- Collect more training data for underrepresented wards

FILES GENERATED:
{'-'*70}
- error_by_ward.csv
- error_by_price.csv
- error_by_location.csv
- error_by_geocoder.csv
- worst_50_predictions.csv
- error_distribution.png
- ward_errors.png
- error_map.png
- geocoder_quality.png
"""

with open('analysis/error_analysis/summary.txt', 'w') as f:
    f.write(report)

print(report)

print("\n" + "="*70)
print("EXPERIMENT 2 COMPLETE!")
print("="*70)
print(f"\nResults saved to: analysis/error_analysis/")

