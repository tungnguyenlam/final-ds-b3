"""
Improved Baseline Model with Enhanced Features
Quick Wins Implementation from the improvement plan
"""

import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from haversine import haversine, Unit
import os
import warnings
warnings.filterwarnings('ignore')

# Hanoi city center (Hoan Kiem Lake)
CITY_CENTER_LAT = 21.0280
CITY_CENTER_LON = 105.8522

def add_city_center_distance(df, use_geocoded=False):
    """Add distance to Hanoi city center"""
    if use_geocoded:
        df['geocoded_lat'] = (df['arcgis_lat'] + df['nominatim_lat']) / 2
        df['geocoded_lon'] = (df['arcgis_lon'] + df['nominatim_lon']) / 2
        
        df['dist_to_center'] = df.apply(
            lambda row: haversine(
                (CITY_CENTER_LAT, CITY_CENTER_LON),
                (row['geocoded_lat'], row['geocoded_lon']),
                unit=Unit.KILOMETERS
            ),
            axis=1
        )
    else:
        df['dist_to_center'] = df.apply(
            lambda row: haversine(
                (CITY_CENTER_LAT, CITY_CENTER_LON),
                (row['latitude'], row['longitude']),
                unit=Unit.KILOMETERS
            ),
            axis=1
        )
    
    df['dist_to_center_bin'] = pd.cut(
        df['dist_to_center'], 
        bins=[0, 5, 10, 15, 20, 100],
        labels=['0-5km', '5-10km', '10-15km', '15-20km', '20+km']
    )
    
    return df

def add_geocoder_features(df):
    """Add geocoder ensemble and confidence features"""
    df['geocoded_lat_avg'] = (df['arcgis_lat'] + df['nominatim_lat']) / 2
    df['geocoded_lon_avg'] = (df['arcgis_lon'] + df['nominatim_lon']) / 2
    
    if 'geocoder_discrepancy' not in df.columns:
        df['geocoder_discrepancy'] = df.apply(
            lambda row: haversine(
                (row['arcgis_lat'], row['arcgis_lon']),
                (row['nominatim_lat'], row['nominatim_lon']),
                unit=Unit.KILOMETERS
            ),
            axis=1
        )
    
    df['geocoder_agreement'] = 1.0 / (1.0 + df['geocoder_discrepancy'])
    return df

def add_price_location_interactions(df):
    """Add price-location interaction features"""
    df['total_value_indicator'] = df['price_per_m2'] * df['area']
    df['log_area'] = np.log1p(df['area'])
    df['log_price_per_m2'] = np.log1p(df['price_per_m2'])
    df['price_percentile'] = df['price_per_m2'].rank(pct=True)
    return df

def add_ward_target_encoding(train_df, test_df, target_cols=['latitude', 'longitude']):
    """Add ward-level target encoding"""
    ward_centroids = train_df.groupby('ward')[target_cols].mean()
    ward_centroids.columns = ['ward_mean_lat', 'ward_mean_lon']
    
    ward_std = train_df.groupby('ward')[target_cols].std()
    ward_std.columns = ['ward_std_lat', 'ward_std_lon']
    
    ward_counts = train_df.groupby('ward').size()
    ward_counts.name = 'ward_sample_count'
    
    train_df = train_df.merge(ward_centroids, on='ward', how='left')
    train_df = train_df.merge(ward_std, on='ward', how='left')
    train_df = train_df.merge(ward_counts, on='ward', how='left')
    
    test_df = test_df.merge(ward_centroids, on='ward', how='left')
    test_df = test_df.merge(ward_std, on='ward', how='left')
    test_df = test_df.merge(ward_counts, on='ward', how='left')
    
    overall_mean_lat = train_df['ward_mean_lat'].mean()
    overall_mean_lon = train_df['ward_mean_lon'].mean()
    
    for df in [train_df, test_df]:
        df['ward_mean_lat'].fillna(overall_mean_lat, inplace=True)
        df['ward_mean_lon'].fillna(overall_mean_lon, inplace=True)
        df['ward_std_lat'].fillna(df['ward_std_lat'].mean(), inplace=True)
        df['ward_std_lon'].fillna(df['ward_std_lon'].mean(), inplace=True)
        df['ward_sample_count'].fillna(1, inplace=True)
    
    return train_df, test_df, ward_centroids

def main():
    print("="*70)
    print("IMPROVED BASELINE MODEL - QUICK WINS")
    print("="*70)
    
    # Load data
    cwd = os.getcwd()
    has_coordinate_df = pd.read_csv(os.path.join(cwd, "data", "has_coordinate_df.csv"))
    
    print(f"\nLoaded {len(has_coordinate_df)} samples with coordinates")
    
    # Apply feature engineering
    print("\n[1/4] Adding city center distance...")
    has_coordinate_df = add_city_center_distance(has_coordinate_df, use_geocoded=False)
    
    print("[2/4] Adding geocoder features...")
    has_coordinate_df = add_geocoder_features(has_coordinate_df)
    
    print("[3/4] Adding price-location interactions...")
    has_coordinate_df = add_price_location_interactions(has_coordinate_df)
    
    # Split data
    train_size = int(len(has_coordinate_df) * 0.8)
    train_df = has_coordinate_df.iloc[:train_size].copy()
    test_df = has_coordinate_df.iloc[train_size:].copy()
    
    print(f"[4/4] Adding ward target encoding...")
    train_df, test_df, ward_centroids = add_ward_target_encoding(train_df, test_df)
    
    print(f"\nTrain: {len(train_df)} | Test: {len(test_df)}")
    print(f"Total features: {len(train_df.columns)}")
    
    # Prepare features
    exclude_cols = ['latitude', 'longitude', 'Unnamed: 0']
    feature_cols = [col for col in train_df.columns if col not in exclude_cols and not col.startswith('Unnamed')]
    
    categorical_cols = ['project_name', 'posted_by', 'street', 'commune', 'ward', 'city', 'dist_to_center_bin']
    categorical_cols = [col for col in categorical_cols if col in feature_cols]
    
    X_train = train_df[feature_cols]
    y_train = train_df[['latitude', 'longitude']]
    X_test = test_df[feature_cols]
    y_test = test_df[['latitude', 'longitude']]
    
    # Fill NaN
    for col in X_train.columns:
        if X_train[col].dtype in ['float64', 'int64']:
            median_val = X_train[col].median()
            X_train[col].fillna(median_val, inplace=True)
            X_test[col].fillna(median_val, inplace=True)
        else:
            X_train[col].fillna('unknown', inplace=True)
            X_test[col].fillna('unknown', inplace=True)
    
    print(f"\nCategorical features: {len(categorical_cols)}")
    
    # Train models
    print("\n" + "="*70)
    print("TRAINING MODELS")
    print("="*70)
    
    print("\nTraining latitude model...")
    lat_model = CatBoostRegressor(
        iterations=500,
        learning_rate=0.05,
        depth=8,
        loss_function='RMSE',
        random_seed=42,
        verbose=100,
        early_stopping_rounds=50,
        cat_features=categorical_cols
    )
    lat_model.fit(X_train, y_train['latitude'])
    
    print("\nTraining longitude model...")
    lon_model = CatBoostRegressor(
        iterations=500,
        learning_rate=0.05,
        depth=8,
        loss_function='RMSE',
        random_seed=42,
        verbose=100,
        early_stopping_rounds=50,
        cat_features=categorical_cols
    )
    lon_model.fit(X_train, y_train['longitude'])
    
    # Evaluate
    y_pred_lat = lat_model.predict(X_test)
    y_pred_lon = lon_model.predict(X_test)
    y_pred = np.column_stack([y_pred_lat, y_pred_lon])
    
    distances = [
        haversine((true[0], true[1]), (pred[0], pred[1]), unit=Unit.KILOMETERS)
        for true, pred in zip(y_test.values, y_pred)
    ]
    
    mae = np.mean(distances)
    rmse = np.sqrt(np.mean(np.square(distances)))
    median = np.median(distances)
    p90 = np.percentile(distances, 90)
    
    print("\n" + "="*70)
    print("TEST SET PERFORMANCE")
    print("="*70)
    print(f"MAE:     {mae:.2f} km")
    print(f"RMSE:    {rmse:.2f} km")
    print(f"Median:  {median:.2f} km")
    print(f"90th %:  {p90:.2f} km")
    print("="*70)
    
    print("\n📊 Comparison with Baseline:")
    print(f"Baseline MAE:  2.76 km (from s2)")
    print(f"Improved MAE:  {mae:.2f} km")
    if mae < 2.76:
        print(f"✓ Improvement: {2.76 - mae:.2f} km ({((2.76 - mae) / 2.76 * 100):.1f}% better)")
    else:
        print(f"⚠ Regression: {mae - 2.76:.2f} km worse")
    
    # Feature importance
    print("\n" + "="*70)
    print("TOP 10 FEATURES (Latitude)")
    print("="*70)
    lat_importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': lat_model.feature_importances_
    }).sort_values('importance', ascending=False)
    print(lat_importance.head(10).to_string(index=False))
    
    # Save models
    lat_model.save_model('improved_baseline_lat_model.cbm')
    lon_model.save_model('improved_baseline_lon_model.cbm')
    print("\n✅ Models saved!")
    
    return mae, rmse, lat_model, lon_model

if __name__ == "__main__":
    main()

