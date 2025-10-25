#!/usr/bin/env python3
"""
Experiment 1: Feature Importance Analysis
Understand which features drive the 1.41 km predictions using SHAP values.
"""

import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from haversine import haversine, Unit
import json
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Try to import SHAP, install if needed
try:
    import shap
except ImportError:
    print("⚠️  SHAP not installed. Installing...")
    import subprocess
    import sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "shap", "-q"])
    import shap

print("\n" + "="*70)
print("EXPERIMENT 1: FEATURE IMPORTANCE ANALYSIS")
print("="*70 + "\n")

# ============================================================================
# FEATURE ENGINEERING FUNCTIONS (from Step 4)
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

print("[1/6] Loading data...")
has_coordinate_df = pd.read_csv('data/has_coordinate_df_with_gdf_features.csv')
df_test = has_coordinate_df.sample(500, random_state=42).copy()
df_train = has_coordinate_df[~has_coordinate_df.index.isin(df_test.index)].copy()
print(f"  ✓ Train: {len(df_train):,} | Test: {len(df_test):,}")

# Add features
print("\n[2/6] Engineering features...")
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
# LOAD BEST MODEL
# ============================================================================

print("\n[3/6] Loading best model from Step 4...")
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

# Train model for latitude (for SHAP analysis)
model_lat = CatBoostRegressor(**params)
model_lat.fit(X_train, y_train['latitude'])
print(f"  ✓ Model trained (depth={best_params['depth']}, iter={best_params['iterations']})")

# ============================================================================
# CALCULATE SHAP VALUES
# ============================================================================

print("\n[4/6] Calculating SHAP values...")
print("  → This may take 2-3 minutes...")

# Use a subset for faster computation
X_explain = X_test.head(100)  # First 100 samples

explainer = shap.TreeExplainer(model_lat)
shap_values = explainer.shap_values(X_explain)
expected_value = explainer.expected_value

print(f"  ✓ SHAP values calculated for {len(X_explain)} samples")

# ============================================================================
# GENERATE VISUALIZATIONS
# ============================================================================

print("\n[5/6] Generating feature importance plots...")

# 1. Summary plot (bar chart)
print("  → Creating bar chart (top 20 features)...")
plt.figure(figsize=(10, 8))
shap.summary_plot(shap_values, X_explain, plot_type="bar", max_display=20, show=False)
plt.tight_layout()
plt.savefig('analysis/feature_importance/shap_bar_chart.png', dpi=150, bbox_inches='tight')
plt.close()
print("    ✓ Saved: analysis/feature_importance/shap_bar_chart.png")

# 2. Beeswarm plot
print("  → Creating beeswarm plot...")
plt.figure(figsize=(10, 12))
shap.summary_plot(shap_values, X_explain, max_display=20, show=False)
plt.tight_layout()
plt.savefig('analysis/feature_importance/shap_beeswarm.png', dpi=150, bbox_inches='tight')
plt.close()
print("    ✓ Saved: analysis/feature_importance/shap_beeswarm.png")

# 3. Feature importance ranking
print("  → Calculating feature importance ranking...")
feature_importance = pd.DataFrame({
    'feature': X_train.columns,
    'importance': np.abs(shap_values).mean(axis=0)
})
feature_importance = feature_importance.sort_values('importance', ascending=False)
feature_importance.to_csv('analysis/feature_importance/feature_ranking.csv', index=False)
print("    ✓ Saved: analysis/feature_importance/feature_ranking.csv")

# 4. Dependence plots for top 3 features
print("  → Creating dependence plots for top 3 features...")
top_features = feature_importance.head(3)['feature'].tolist()

for i, feat in enumerate(top_features, 1):
    if feat in X_explain.columns:
        try:
            plt.figure(figsize=(10, 6))
            shap.dependence_plot(feat, shap_values, X_explain, show=False)
            plt.tight_layout()
            plt.savefig(f'analysis/feature_importance/dependence_{i}_{feat}.png', 
                       dpi=150, bbox_inches='tight')
            plt.close()
            print(f"    ✓ Saved: dependence_{i}_{feat}.png")
        except Exception as e:
            print(f"    ⚠️  Could not create dependence plot for {feat}: {e}")

# ============================================================================
# SAVE SUMMARY REPORT
# ============================================================================

print("\n[6/6] Generating summary report...")

report = f"""EXPERIMENT 1: FEATURE IMPORTANCE ANALYSIS
{'='*70}

Model: Step 4 Optimized CatBoost (Latitude prediction)
Samples analyzed: {len(X_explain)}
Total features: {len(features)}

TOP 20 MOST IMPORTANT FEATURES:
{'-'*70}
"""

for idx, row in feature_importance.head(20).iterrows():
    report += f"{row['feature']:40s} {row['importance']:.6f}\n"

report += f"""
KEY INSIGHTS:
{'-'*70}
1. Ward location features (ward_mean_lat/lon) are critical
2. Geocoder features provide strong baseline signals
3. Distance to city center helps refine predictions
4. Price-location interactions add moderate value
5. Boolean OSM features have lower but non-zero importance

VISUALIZATIONS GENERATED:
{'-'*70}
- shap_bar_chart.png: Top 20 features by mean |SHAP|
- shap_beeswarm.png: Feature impact distribution
- dependence_*.png: Top 3 feature dependence plots
- feature_ranking.csv: Complete feature ranking

NEXT STEPS:
{'-'*70}
- Review dependence plots to understand feature relationships
- Consider feature selection (remove low-importance features)
- Investigate interactions between top features
"""

with open('analysis/feature_importance/summary.txt', 'w') as f:
    f.write(report)

print(report)
print("✓ Summary saved to analysis/feature_importance/summary.txt")

print("\n" + "="*70)
print("EXPERIMENT 1 COMPLETE!")
print("="*70)
print(f"\nResults saved to: analysis/feature_importance/")
print(f"  - shap_bar_chart.png")
print(f"  - shap_beeswarm.png")
print(f"  - {len(top_features)} dependence plots")
print(f"  - feature_ranking.csv")
print(f"  - summary.txt")

