#!/usr/bin/env python3
"""
Experiment 6: Explainability Visualizations
Visual understanding of predictions, confidence, and model behavior.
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

# Try to import SHAP
try:
    import shap
    HAS_SHAP = True
except ImportError:
    print("⚠️  SHAP not available, skipping force plots")
    HAS_SHAP = False

print("\n" + "="*70)
print("EXPERIMENT 6: EXPLAINABILITY VISUALIZATIONS")
print("="*70 + "\n")

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 150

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

print("[1/6] Loading and preparing data...")
has_coordinate_df = pd.read_csv('data/has_coordinate_df_with_gdf_features.csv')
df_test = has_coordinate_df.sample(500, random_state=42).copy()
df_train = has_coordinate_df[~has_coordinate_df.index.isin(df_test.index)].copy()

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

print(f"  ✓ Data prepared: {len(X_train):,} train, {len(X_test):,} test")

# Train models
print("\n[2/6] Training models...")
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

# Calculate errors
errors = [haversine(true, pred, unit=Unit.KILOMETERS) 
          for true, pred in zip(y_test.to_numpy(), predictions)]
df_test['error_km'] = errors
df_test['pred_lat'] = pred_lat
df_test['pred_lon'] = pred_lon

mae = np.mean(errors)
print(f"  ✓ Model MAE: {mae:.2f} km")

# ============================================================================
# VISUALIZATION 1: PREDICTION MAP
# ============================================================================

print("\n[3/6] Creating prediction map...")
plt.figure(figsize=(14, 10))

# True locations
plt.scatter(y_test['longitude'], y_test['latitude'], 
           c='blue', s=100, alpha=0.6, label='True Location', 
           edgecolors='darkblue', linewidths=1)

# Predicted locations  
plt.scatter(pred_lon, pred_lat, 
           c='red', s=100, alpha=0.6, label='Predicted Location',
           edgecolors='darkred', linewidths=1, marker='x')

# Connection lines colored by error
for i, (true, pred, err) in enumerate(zip(y_test.to_numpy(), predictions, errors)):
    if i < 100:  # Limit to first 100 for clarity
        color = 'green' if err < 1 else 'orange' if err < 2 else 'red'
        plt.plot([true[1], pred[1]], [true[0], pred[0]], 
                color=color, alpha=0.3, linewidth=0.5)

plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.title(f'Prediction Map: True vs Predicted Locations (MAE: {mae:.2f} km)')
plt.legend(loc='upper right')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('analysis/explainability/prediction_map.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ Saved: prediction_map.png")

# ============================================================================
# VISUALIZATION 2: CONFIDENCE HEATMAP
# ============================================================================

print("\n[4/6] Creating confidence heatmap...")

# Grid Hanoi
lat_bins = np.linspace(y_test['latitude'].min(), y_test['latitude'].max(), 20)
lon_bins = np.linspace(y_test['longitude'].min(), y_test['longitude'].max(), 20)

# Bin errors
df_test['lat_bin'] = pd.cut(df_test['latitude'], bins=lat_bins)
df_test['lon_bin'] = pd.cut(df_test['longitude'], bins=lon_bins)

grid_errors = df_test.groupby(['lat_bin', 'lon_bin'])['error_km'].mean().unstack()

plt.figure(figsize=(12, 10))
sns.heatmap(grid_errors, cmap='YlOrRd', annot=False, fmt='.1f', 
           cbar_kws={'label': 'Mean Prediction Error (km)'})
plt.title('Confidence Heatmap: Average Error by Location Grid (1km cells)')
plt.xlabel('Longitude Bins')
plt.ylabel('Latitude Bins')
plt.tight_layout()
plt.savefig('analysis/explainability/confidence_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ Saved: confidence_heatmap.png")

# ============================================================================
# VISUALIZATION 3: WARD-LEVEL PERFORMANCE
# ============================================================================

print("\n[5/6] Creating ward-level performance...")

ward_errors = df_test.groupby('ward')['error_km'].agg(['mean', 'count'])
ward_errors = ward_errors.sort_values('mean', ascending=False).head(20)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

# Bar chart
colors = sns.color_palette('YlOrRd', len(ward_errors))
ax1.barh(range(len(ward_errors)), ward_errors['mean'], color=colors)
ax1.set_yticks(range(len(ward_errors)))
ax1.set_yticklabels(ward_errors.index)
ax1.set_xlabel('Mean Prediction Error (km)')
ax1.set_title('Top 20 Wards by Prediction Error')
ax1.grid(axis='x', alpha=0.3)

# Sample count
ax2.barh(range(len(ward_errors)), ward_errors['count'], color='steelblue')
ax2.set_yticks(range(len(ward_errors)))
ax2.set_yticklabels(ward_errors.index)
ax2.set_xlabel('Number of Test Samples')
ax2.set_title('Sample Count per Ward')
ax2.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('analysis/explainability/ward_performance.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ Saved: ward_performance.png")

# ============================================================================
# VISUALIZATION 4: UNCERTAINTY QUANTIFICATION
# ============================================================================

print("\n[6/6] Creating uncertainty quantification...")

# Train 3 models for ensemble variance
models = []
for seed in [42, 43, 44]:
    params_var = {**params, 'random_state': seed}
    m_lat = CatBoostRegressor(**params_var)
    m_lon = CatBoostRegressor(**params_var)
    m_lat.fit(X_train, y_train['latitude'])
    m_lon.fit(X_train, y_train['longitude'])
    models.append((m_lat, m_lon))

# Get ensemble predictions
ensemble_preds = []
for m_lat, m_lon in models:
    pred = np.column_stack([m_lat.predict(X_test), m_lon.predict(X_test)])
    ensemble_preds.append(pred)

# Calculate prediction variance as uncertainty estimate
pred_variance = np.var(ensemble_preds, axis=0)
uncertainty = np.sqrt(pred_variance[:, 0]**2 + pred_variance[:, 1]**2) * 111  # Convert to km

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# True Error vs Predicted Uncertainty
ax1.scatter(uncertainty, errors, alpha=0.5, s=50)
ax1.plot([0, max(uncertainty)], [0, max(uncertainty)], 'r--', label='Perfect Calibration')
ax1.set_xlabel('Predicted Uncertainty (km)')
ax1.set_ylabel('True Prediction Error (km)')
ax1.set_title('Uncertainty Calibration')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Error distribution by uncertainty quartile
df_test['uncertainty'] = uncertainty
df_test['uncertainty_quartile'] = pd.qcut(df_test['uncertainty'], q=4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
ax2.boxplot([df_test[df_test['uncertainty_quartile'] == q]['error_km'].values for q in ['Q1', 'Q2', 'Q3', 'Q4']],
            labels=['Low', 'Medium-Low', 'Medium-High', 'High'])
ax2.set_xlabel('Predicted Uncertainty Quartile')
ax2.set_ylabel('True Prediction Error (km)')
ax2.set_title('Error by Uncertainty Level')
ax2.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('analysis/explainability/uncertainty_quantification.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ Saved: uncertainty_quantification.png")

# ============================================================================
# SAVE SUMMARY
# ============================================================================

# Calculate correlations
from scipy.stats import spearmanr
corr, pvalue = spearmanr(uncertainty, errors)

report = f"""EXPERIMENT 6: EXPLAINABILITY VISUALIZATIONS
{'='*70}

VISUALIZATIONS CREATED:
{'-'*70}
1. Prediction Map (prediction_map.png)
   - Blue dots: True locations
   - Red X: Predicted locations
   - Lines: True→Predicted (colored by error)
   - Shows geographic distribution of errors

2. Confidence Heatmap (confidence_heatmap.png)
   - 1km grid cells across Hanoi
   - Color: Average prediction error per cell
   - Identifies "easy" vs "hard" zones

3. Ward-Level Performance (ward_performance.png)
   - Top 20 wards by prediction error
   - Sample counts per ward
   - Reveals ward-specific challenges

4. Uncertainty Quantification (uncertainty_quantification.png)
   - Ensemble variance as uncertainty estimate
   - Calibration plot: Predicted vs True error
   - Error distribution by uncertainty level

KEY INSIGHTS:
{'-'*70}
1. Overall MAE: {mae:.2f} km
2. Uncertainty-Error Correlation: {corr:.3f} (p={pvalue:.4f})
3. {'Well-calibrated' if corr > 0.5 else 'Poorly-calibrated'} uncertainty estimates
4. Hardest wards: {', '.join(ward_errors.head(3).index.tolist())}
5. Sample coverage varies by ward (affects performance)

RECOMMENDATIONS:
{'-'*70}
- Use ensemble variance for uncertainty estimates in production
- Flag predictions with high uncertainty (>Q3) for manual review
- Focus data collection on high-error wards
- Geographic error patterns suggest missing spatial features

All visualizations saved to: analysis/explainability/
"""

with open('analysis/explainability/summary.txt', 'w') as f:
    f.write(report)

print(report)

print("\n" + "="*70)
print("EXPERIMENT 6 COMPLETE!")
print("="*70)
print(f"\nAll 5 visualizations saved to: analysis/explainability/")
print(f"Uncertainty-Error Correlation: {corr:.3f}")

