#!/usr/bin/env python3
"""
Exploratory Data Analysis for Hanoi Real Estate Dataset
Analyzes has_coordinate_df_with_gdf_features.csv for geolocation prediction task
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats
from sklearn.metrics import r2_score
import warnings
warnings.filterwarnings('ignore')

# Set professional style
sns.set_style("whitegrid")
plt.rcParams.update({
    'font.size': 12,
    'axes.titlesize': 16,
    'axes.labelsize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12,
    'figure.titlesize': 18
})

print("="*70)
print("EXPLORATORY DATA ANALYSIS - HANOI REAL ESTATE")
print("="*70)

# Create output directories
Path("results/eda_plots").mkdir(parents=True, exist_ok=True)
Path("results").mkdir(exist_ok=True)

# ============================================================================
# 1. DATASET OVERVIEW
# ============================================================================

print("\n[1/7] Dataset Overview")
print("-"*70)

df = pd.read_csv('data/has_coordinate_df_with_gdf_features.csv')
print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

print("\nColumn types:")
print(df.dtypes.value_counts())

print("\nMissing values:")
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
missing_df = pd.DataFrame({
    'Missing Count': missing,
    'Percentage': missing_pct
})
missing_df = missing_df[missing_df['Missing Count'] > 0].sort_values('Missing Count', ascending=False)
if len(missing_df) > 0:
    print(missing_df.head(10))
else:
    print("No missing values")

print(f"\nDuplicate rows: {df.duplicated().sum()}")

# ============================================================================
# 2. TARGET VARIABLE ANALYSIS
# ============================================================================

print("\n[2/7] Target Variable Analysis (Latitude/Longitude)")
print("-"*70)

print("\nLatitude statistics:")
print(df['latitude'].describe())

print("\nLongitude statistics:")
print(df['longitude'].describe())

# Geographic scatter plot
fig, ax = plt.subplots(figsize=(12, 10))
scatter = ax.scatter(df['longitude'], df['latitude'], alpha=0.3, s=3, c='steelblue', edgecolors='none')
ax.set_xlabel('Longitude')
ax.set_ylabel('Latitude')
ax.set_title(f'Geographic Distribution of Listings (n={len(df):,})')
ax.grid(True, alpha=0.3, linestyle='--')
# Add text box with statistics
textstr = f'Mean: ({df["longitude"].mean():.4f}, {df["latitude"].mean():.4f})'
ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=11,
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
plt.savefig('results/eda_plots/01_geographic_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: results/eda_plots/01_geographic_distribution.png")

# Ward distribution
if 'ward' in df.columns:
    print("\nTop 10 wards by listing count:")
    ward_counts = df['ward'].value_counts().head(10)
    print(ward_counts)

# ============================================================================
# 3. NUMERICAL FEATURES
# ============================================================================

print("\n[3/7] Numerical Features Analysis")
print("-"*70)

# Price per m2
if 'price_per_m2' in df.columns:
    print("\nPrice per m2 statistics:")
    print(df['price_per_m2'].describe())
    
    fig, ax = plt.subplots(figsize=(12, 6))
    n, bins, patches = ax.hist(df['price_per_m2'], bins=50, edgecolor='black', alpha=0.7, color='steelblue', label='Histogram')
    
    # Add KDE overlay
    from scipy.stats import gaussian_kde
    kde = gaussian_kde(df['price_per_m2'].dropna())
    x_kde = np.linspace(df['price_per_m2'].min(), df['price_per_m2'].max(), 200)
    ax2 = ax.twinx()
    ax2.plot(x_kde, kde(x_kde), 'r-', lw=2, label='KDE')
    ax2.set_ylabel('Density', color='r')
    ax2.tick_params(axis='y', labelcolor='r')
    
    # Add statistical lines
    ax.axvline(df['price_per_m2'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {df["price_per_m2"].mean():.2f}')
    ax.axvline(df['price_per_m2'].median(), color='green', linestyle='--', linewidth=2, label=f'Median: {df["price_per_m2"].median():.2f}')
    
    # Add percentile lines
    ax.axvline(df['price_per_m2'].quantile(0.25), color='orange', linestyle=':', alpha=0.7, label='25th percentile')
    ax.axvline(df['price_per_m2'].quantile(0.75), color='orange', linestyle=':', alpha=0.7, label='75th percentile')
    
    ax.set_xlabel('Price per m2', fontsize=14)
    ax.set_ylabel('Frequency', fontsize=14)
    ax.set_title(f'Distribution of Price per m2 (n={len(df):,})', fontsize=16)
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/eda_plots/02_price_per_m2_dist.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: results/eda_plots/02_price_per_m2_dist.png")

# Area
if 'area' in df.columns:
    print("\nArea statistics:")
    print(df['area'].describe())
    
    fig, ax = plt.subplots(figsize=(12, 6))
    n, bins, patches = ax.hist(df['area'], bins=50, edgecolor='black', alpha=0.7, color='forestgreen', label='Histogram')
    
    # Add KDE overlay
    kde = gaussian_kde(df['area'].dropna())
    x_kde = np.linspace(df['area'].min(), df['area'].max(), 200)
    ax2 = ax.twinx()
    ax2.plot(x_kde, kde(x_kde), 'r-', lw=2, label='KDE')
    ax2.set_ylabel('Density', color='r')
    ax2.tick_params(axis='y', labelcolor='r')
    
    # Add statistical lines
    ax.axvline(df['area'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {df["area"].mean():.2f}')
    ax.axvline(df['area'].median(), color='green', linestyle='--', linewidth=2, label=f'Median: {df["area"].median():.2f}')
    
    ax.set_xlabel('Area (m2)', fontsize=14)
    ax.set_ylabel('Frequency', fontsize=14)
    ax.set_title(f'Distribution of Area (n={len(df):,})', fontsize=16)
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/eda_plots/03_area_dist.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: results/eda_plots/03_area_dist.png")

# Distance to center
if 'dist_to_center' in df.columns:
    print("\nDistance to center statistics:")
    print(df['dist_to_center'].describe())
    
    plt.figure(figsize=(10, 6))
    plt.hist(df['dist_to_center'], bins=50, edgecolor='black')
    plt.xlabel('Distance to Center (km)')
    plt.ylabel('Frequency')
    plt.title('Distribution of Distance to City Center')
    plt.savefig('results/eda_plots/04_dist_to_center.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: results/eda_plots/04_dist_to_center.png")

# OSM features summary
osm_cols = [col for col in df.columns if any(x in col for x in ['amenity_', 'building_', 'highway_', 'leisure_', 'natural_', 'tourism_', 'historic_'])]
if len(osm_cols) > 0:
    print(f"\nOSM proximity features: {len(osm_cols)} columns")
    print("Top 10 OSM features by total count:")
    osm_sums = df[osm_cols].sum().sort_values(ascending=False).head(10)
    print(osm_sums)

# ============================================================================
# OSM FEATURES DETAILED ANALYSIS
# ============================================================================

if len(osm_cols) > 0:
    print("\n[3.5/7] OSM Proximity Features Analysis")
    print("-"*70)
    
    # Group by feature type and distance
    feature_types = {}
    for col in osm_cols:
        if '_' in col:
            parts = col.split('_')
            if len(parts) >= 2:
                feature_type = '_'.join(parts[:-1])
                distance = parts[-1]
                
                if feature_type not in feature_types:
                    feature_types[feature_type] = {}
                feature_types[feature_type][distance] = col
    
    print(f"\nFeature types found: {len(feature_types)}")
    for ftype in list(feature_types.keys())[:10]:
        print(f"  {ftype}: {len(feature_types[ftype])} distance ranges")
    
    # Summary statistics for each type
    print("\nMean counts by feature type and distance:")
    for ftype in ['amenity', 'building', 'highway', 'leisure', 'natural', 'tourism', 'historic']:
        if ftype in feature_types:
            stats = []
            for dist in ['200', '500', '1000']:
                if dist in feature_types[ftype]:
                    col = feature_types[ftype][dist]
                    stats.append(df[col].mean())
                else:
                    stats.append(0)
            print(f"  {ftype:15s}: {stats[0]:8.1f} (200m) | {stats[1]:8.1f} (500m) | {stats[2]:8.1f} (1000m)")
    
    # Distribution plots for key OSM features
    key_features = ['amenity', 'building', 'highway']
    fig, axes = plt.subplots(3, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    plot_idx = 0
    for ftype in key_features:
        if ftype in feature_types:
            for dist in ['200', '500', '1000']:
                if dist in feature_types[ftype]:
                    col = feature_types[ftype][dist]
                    df[col].hist(bins=30, ax=axes[plot_idx], edgecolor='black')
                    axes[plot_idx].set_title(f'{ftype}_{dist}m')
                    axes[plot_idx].set_xlabel('Count')
                    axes[plot_idx].set_ylabel('Frequency')
                    plot_idx += 1
    
    # Remove empty subplots
    for i in range(plot_idx, len(axes)):
        axes[i].remove()
    
    plt.tight_layout()
    plt.savefig('results/eda_plots/11_osm_distributions_grid.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: results/eda_plots/11_osm_distributions_grid.png")
    
    # Comparison across distance ranges
    fig, axes = plt.subplots(1, len(key_features), figsize=(18, 5))
    if len(key_features) == 1:
        axes = [axes]
    
    for idx, ftype in enumerate(key_features):
        if ftype in feature_types and len(axes) > idx:
            data = []
            labels = []
            for dist in ['200', '500', '1000']:
                if dist in feature_types[ftype]:
                    col = feature_types[ftype][dist]
                    data.append(df[col].values)
                    labels.append(f'{dist}m')
            
            if data:
                bp = axes[idx].boxplot(data, labels=labels, patch_artist=True)
                for patch in bp['boxes']:
                    patch.set_facecolor('lightblue')
                axes[idx].set_title(f'{ftype}')
                axes[idx].set_ylabel('Feature Count')
                axes[idx].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/eda_plots/12_osm_by_distance.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: results/eda_plots/12_osm_by_distance.png")
    
    # Spatial analysis: lat/lon colored by OSM density
    if 'latitude' in df.columns and 'longitude' in df.columns:
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # Amenity density
        if 'amenity_1000' in df.columns:
            scatter = axes[0].scatter(df['longitude'], df['latitude'], 
                                    c=df['amenity_1000'], cmap='viridis', 
                                    alpha=0.6, s=10)
            axes[0].set_title('Spatial Distribution - Amenity Density (1000m)')
            axes[0].set_xlabel('Longitude')
            axes[0].set_ylabel('Latitude')
            plt.colorbar(scatter, ax=axes[0], label='Amenity Count')
        
        # Building density
        if 'building_1000' in df.columns:
            scatter = axes[1].scatter(df['longitude'], df['latitude'], 
                                    c=df['building_1000'], cmap='plasma', 
                                    alpha=0.6, s=10)
            axes[1].set_title('Spatial Distribution - Building Density (1000m)')
            axes[1].set_xlabel('Longitude')
            axes[1].set_ylabel('Latitude')
            plt.colorbar(scatter, ax=axes[1], label='Building Count')
        
        # Highway density
        if 'highway_1000' in df.columns:
            scatter = axes[2].scatter(df['longitude'], df['latitude'], 
                                    c=df['highway_1000'], cmap='coolwarm', 
                                    alpha=0.6, s=10)
            axes[2].set_title('Spatial Distribution - Highway Density (1000m)')
            axes[2].set_xlabel('Longitude')
            axes[2].set_ylabel('Latitude')
            plt.colorbar(scatter, ax=axes[2], label='Highway Count')
        
        plt.tight_layout()
        plt.savefig('results/eda_plots/13_osm_spatial_density.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("Saved: results/eda_plots/13_osm_spatial_density.png")
    
    # Top OSM features correlated with lat/lon
    numeric_df = df.select_dtypes(include=[np.number])
    osm_numeric_cols = [col for col in numeric_df.columns if col in osm_cols]
    
    if len(osm_numeric_cols) > 0 and 'latitude' in numeric_df.columns:
        corr_with_lat = numeric_df[osm_numeric_cols + ['latitude']].corr()['latitude'][osm_numeric_cols].sort_values(key=abs, ascending=False)
        corr_with_lon = numeric_df[osm_numeric_cols + ['longitude']].corr()['longitude'][osm_numeric_cols].sort_values(key=abs, ascending=False)
        
        print("\nTop 10 OSM features correlated with latitude:")
        print(corr_with_lat.head(10))
        
        print("\nTop 10 OSM features correlated with longitude:")
        print(corr_with_lon.head(10))
        
        # Correlation heatmap of top OSM features
        top_features = list(corr_with_lat.head(10).index) + list(corr_with_lon.head(5).index)
        top_features = list(set(top_features))
        
        if len(top_features) > 0:
            corr_matrix_osm = numeric_df[top_features + ['latitude', 'longitude']].corr()
            
            plt.figure(figsize=(12, 10))
            sns.heatmap(corr_matrix_osm, annot=True, fmt='.2f', cmap='coolwarm', center=0)
            plt.title('Correlation: Top OSM Features vs Latitude/Longitude')
            plt.tight_layout()
            plt.savefig('results/eda_plots/14_osm_correlation_heatmap.png', dpi=150, bbox_inches='tight')
            plt.close()
            print("Saved: results/eda_plots/14_osm_correlation_heatmap.png")

# Correlation with targets
print("\nCorrelation with target variables:")
corr_features = ['latitude', 'longitude', 'price_per_m2', 'area', 'dist_to_center']
if all(col in df.columns for col in corr_features):
    corr_matrix = df[corr_features].corr()
    print(corr_matrix[['latitude', 'longitude']].round(3))
    
    # Correlation heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, fmt='.3f', cmap='coolwarm', center=0)
    plt.title('Correlation Matrix')
    plt.savefig('results/eda_plots/05_correlation_matrix.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: results/eda_plots/05_correlation_matrix.png")

# ============================================================================
# 4. CATEGORICAL FEATURES
# ============================================================================

print("\n[4/7] Categorical Features Analysis")
print("-"*70)

cat_cols = ['ward', 'city', 'commune', 'posted_by', 'project_name']
for col in cat_cols:
    if col in df.columns:
        print(f"\n{col}:")
        print(f"  Unique values: {df[col].nunique()}")
        print(f"  Top 5:")
        print(df[col].value_counts().head(5))

# ============================================================================
# 5. FEATURE RELATIONSHIPS
# ============================================================================

print("\n[5/7] Feature Relationships")
print("-"*70)

# Price vs area
if all(col in df.columns for col in ['price_per_m2', 'area']):
    fig, ax = plt.subplots(figsize=(12, 8))
    scatter = ax.scatter(df['area'], df['price_per_m2'], alpha=0.4, s=5, c='steelblue', edgecolors='none')
    
    # Calculate correlation and R²
    corr = df[['area', 'price_per_m2']].corr().iloc[0,1]
    z = np.polyfit(df['area'], df['price_per_m2'], 1)
    p = np.poly1d(z)
    x_line = np.linspace(df['area'].min(), df['area'].max(), 100)
    ax.plot(x_line, p(x_line), "r-", lw=2, label=f'Trend: y={z[0]:.4f}x+{z[1]:.2f}')
    
    # Calculate R²
    y_pred = p(df['area'])
    ss_res = np.sum((df['price_per_m2'] - y_pred) ** 2)
    ss_tot = np.sum((df['price_per_m2'] - df['price_per_m2'].mean()) ** 2)
    r2 = 1 - (ss_res / ss_tot)
    
    ax.set_xlabel('Area (m2)', fontsize=14)
    ax.set_ylabel('Price per m2', fontsize=14)
    ax.set_title(f'Price per m2 vs Area (n={len(df):,})', fontsize=16)
    ax.text(0.05, 0.95, f'R² = {r2:.3f}\nr = {corr:.3f}', transform=ax.transAxes,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8), fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/eda_plots/06_price_vs_area.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: results/eda_plots/06_price_vs_area.png")

# Price vs distance to center
if all(col in df.columns for col in ['price_per_m2', 'dist_to_center']):
    plt.figure(figsize=(10, 6))
    plt.scatter(df['dist_to_center'], df['price_per_m2'], alpha=0.3, s=1)
    plt.xlabel('Distance to Center (km)')
    plt.ylabel('Price per m2')
    plt.title('Price per m2 vs Distance to Center')
    plt.savefig('results/eda_plots/07_price_vs_dist.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: results/eda_plots/07_price_vs_dist.png")

# Ward-level statistics
if 'ward' in df.columns and all(col in df.columns for col in ['latitude', 'longitude']):
    ward_stats = df.groupby('ward').agg({
        'latitude': 'mean',
        'longitude': 'mean',
        'price_per_m2': 'mean',
        'area': 'mean'
    }).reset_index()
    
    print(f"\nWard-level statistics (top 5 wards):")
    print(ward_stats.head())
    
    # Ward centroids scatter
    plt.figure(figsize=(12, 8))
    scatter = plt.scatter(ward_stats['longitude'], ward_stats['latitude'], 
                         c=ward_stats['price_per_m2'], cmap='viridis', s=100, alpha=0.7)
    plt.colorbar(scatter, label='Mean Price per m2')
    plt.xlabel('Longitude')
    plt.ylabel('Latitude')
    plt.title('Ward Centroids with Mean Price Coloring')
    plt.savefig('results/eda_plots/08_ward_centroids.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: results/eda_plots/08_ward_centroids.png")

# Geocoder discrepancy
if 'geocoder_discrepancy' in df.columns:
    print("\nGeocoder discrepancy statistics:")
    print(df['geocoder_discrepancy'].describe())
    
    plt.figure(figsize=(10, 6))
    plt.hist(df['geocoder_discrepancy'], bins=50, edgecolor='black')
    plt.xlabel('Geocoder Discrepancy (km)')
    plt.ylabel('Frequency')
    plt.title('Distribution of Geocoder Discrepancy')
    plt.savefig('results/eda_plots/09_geocoder_discrepancy.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: results/eda_plots/09_geocoder_discrepancy.png")

# ============================================================================
# 6. VISUALIZATIONS
# ============================================================================

print("\n[6/7] Generating Additional Visualizations")
print("-"*70)

# Box plots for outlier detection
numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
key_cols = ['latitude', 'longitude', 'price_per_m2', 'area', 'dist_to_center']
plot_cols = [col for col in key_cols if col in numerical_cols][:4]

if len(plot_cols) > 0:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()
    for i, col in enumerate(plot_cols):
        df.boxplot(column=col, ax=axes[i])
        axes[i].set_title(f'{col} Distribution')
    plt.tight_layout()
    plt.savefig('results/eda_plots/10_boxplots.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: results/eda_plots/10_boxplots.png")

# Feature importance preview (correlation with lat/lon)
if 'latitude' in df.columns and 'longitude' in df.columns:
    # Select only numeric columns for correlation
    numeric_df = df.select_dtypes(include=[np.number])
    
    print("\nTop 15 features correlated with latitude:")
    corr_lat = numeric_df.corr()['latitude'].sort_values(key=abs, ascending=False).head(15)
    print(corr_lat)
    
    print("\nTop 15 features correlated with longitude:")
    corr_lon = numeric_df.corr()['longitude'].sort_values(key=abs, ascending=False).head(15)
    print(corr_lon)

# ============================================================================
# 7. SAVE SUMMARY REPORT
# ============================================================================

# ============================================================================
# 7. ADDITIONAL INSIGHTFUL PLOTS
# ============================================================================

print("\n[7/8] Generating Additional Insightful Plots")
print("-"*70)

# Price distribution by ward (violin plot)
if 'ward' in df.columns and 'price_per_m2' in df.columns:
    top_wards = df['ward'].value_counts().head(10).index
    df_top_wards = df[df['ward'].isin(top_wards)]
    
    fig, ax = plt.subplots(figsize=(14, 6))
    sns.violinplot(data=df_top_wards, x='ward', y='price_per_m2', ax=ax)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
    ax.set_title('Price Distribution by Top 10 Wards')
    ax.set_ylabel('Price per m2')
    plt.tight_layout()
    plt.savefig('results/eda_plots/15_price_by_ward_violin.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: results/eda_plots/15_price_by_ward_violin.png")

# Price vs distance with trend line
if all(col in df.columns for col in ['price_per_m2', 'dist_to_center']):
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.scatter(df['dist_to_center'], df['price_per_m2'], alpha=0.3, s=5)
    
    # Add trend line
    z = np.polyfit(df['dist_to_center'], df['price_per_m2'], 1)
    p = np.poly1d(z)
    ax.plot(df['dist_to_center'].sort_values(), p(df['dist_to_center'].sort_values()), 
            "r--", lw=2, label=f'Trend: y={z[0]:.2f}x+{z[1]:.1f}')
    
    ax.set_xlabel('Distance to Center (km)')
    ax.set_ylabel('Price per m2')
    ax.set_title('Price Gradient from City Center (with trend line)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/eda_plots/16_price_distance_trend.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: results/eda_plots/16_price_distance_trend.png")

# Listing density heatmap
if 'latitude' in df.columns and 'longitude' in df.columns:
    fig, ax = plt.subplots(figsize=(12, 10))
    hb = ax.hexbin(df['longitude'], df['latitude'], gridsize=30, cmap='Blues', mincnt=1)
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')
    ax.set_title('Listing Density Heatmap')
    plt.colorbar(hb, ax=ax, label='Number of Listings')
    plt.tight_layout()
    plt.savefig('results/eda_plots/17_listing_density_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: results/eda_plots/17_listing_density_heatmap.png")

# Radial distribution from center
if 'dist_to_center' in df.columns:
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(df['dist_to_center'], bins=40, edgecolor='black', alpha=0.7)
    ax.axvline(df['dist_to_center'].mean(), color='red', linestyle='--', 
               label=f'Mean: {df["dist_to_center"].mean():.2f} km')
    ax.axvline(df['dist_to_center'].median(), color='green', linestyle='--', 
               label=f'Median: {df["dist_to_center"].median():.2f} km')
    ax.set_xlabel('Distance to Center (km)')
    ax.set_ylabel('Frequency')
    ax.set_title('Radial Distribution of Listings from City Center')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/eda_plots/18_radial_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: results/eda_plots/18_radial_distribution.png")

# OSM features vs price
if 'price_per_m2' in df.columns:
    key_osm_features = ['amenity_1000', 'building_1000', 'highway_1000']
    available_features = [f for f in key_osm_features if f in df.columns][:2]
    
    if len(available_features) >= 2:
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Amenity vs price
        if 'amenity_1000' in df.columns:
            axes[0].scatter(df['amenity_1000'], df['price_per_m2'], alpha=0.3, s=5)
            axes[0].set_xlabel('Amenity Count (1000m)')
            axes[0].set_ylabel('Price per m2')
            axes[0].set_title('Price vs Amenity Density')
            
            # Add trend line
            z = np.polyfit(df['amenity_1000'], df['price_per_m2'], 1)
            p = np.poly1d(z)
            axes[0].plot(df['amenity_1000'].sort_values(), p(df['amenity_1000'].sort_values()), 
                        "r--", lw=2)
        
        # Building vs price
        if 'building_1000' in df.columns:
            axes[1].scatter(df['building_1000'], df['price_per_m2'], alpha=0.3, s=5)
            axes[1].set_xlabel('Building Count (1000m)')
            axes[1].set_ylabel('Price per m2')
            axes[1].set_title('Price vs Building Density')
            
            # Add trend line
            z = np.polyfit(df['building_1000'], df['price_per_m2'], 1)
            p = np.poly1d(z)
            axes[1].plot(df['building_1000'].sort_values(), p(df['building_1000'].sort_values()), 
                        "r--", lw=2)
        
        plt.tight_layout()
        plt.savefig('results/eda_plots/20_osm_vs_price.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("Saved: results/eda_plots/20_osm_vs_price.png")

# Top sellers bar chart
if 'posted_by' in df.columns:
    fig, ax = plt.subplots(figsize=(12, 6))
    top_sellers = df['posted_by'].value_counts().head(15)
    ax.barh(range(len(top_sellers)), top_sellers.values)
    ax.set_yticks(range(len(top_sellers)))
    ax.set_yticklabels(top_sellers.index)
    ax.set_xlabel('Number of Listings')
    ax.set_title('Top 15 Sellers by Listings Count')
    plt.tight_layout()
    plt.savefig('results/eda_plots/22_top_sellers.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: results/eda_plots/22_top_sellers.png")

# Price by distance bins
if all(col in df.columns for col in ['price_per_m2', 'dist_to_center']):
    df['dist_bin'] = pd.cut(df['dist_to_center'], 
                           bins=[0, 5, 10, 15, 20, 30, 100],
                           labels=['0-5km', '5-10km', '10-15km', '15-20km', '20-30km', '30+km'])
    
    fig, ax = plt.subplots(figsize=(12, 6))
    df.boxplot(column='price_per_m2', by='dist_bin', ax=ax)
    ax.set_title('Price Distribution by Distance from Center')
    ax.set_xlabel('Distance Bin')
    ax.set_ylabel('Price per m2')
    plt.tight_layout()
    plt.savefig('results/eda_plots/23_price_by_distance_bins.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: results/eda_plots/23_price_by_distance_bins.png")

# Feature variance analysis
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
key_features = ['latitude', 'longitude', 'price_per_m2', 'area', 'dist_to_center']
available_features = [f for f in key_features if f in numeric_cols]
osm_cols = [col for col in numeric_cols if any(x in col for x in ['amenity_', 'building_', 'highway_'])]
top_osm = [col for col in osm_cols if '1000' in col][:5]

if available_features:
    fig, ax = plt.subplots(figsize=(12, 6))
    feature_std = [df[col].std() for col in available_features]
    ax.barh(available_features, feature_std)
    ax.set_xlabel('Standard Deviation')
    ax.set_title('Feature Variance Analysis')
    plt.tight_layout()
    plt.savefig('results/eda_plots/24_feature_variance.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: results/eda_plots/24_feature_variance.png")

# Geocoder spatial accuracy
if 'geocoder_discrepancy' in df.columns and 'latitude' in df.columns and 'longitude' in df.columns:
    fig, ax = plt.subplots(figsize=(12, 10))
    scatter = ax.scatter(df['longitude'], df['latitude'], 
                        c=df['geocoder_discrepancy'], cmap='RdYlGn_r', 
                        alpha=0.6, s=10, vmax=50)
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')
    ax.set_title('Spatial Distribution of Geocoder Error')
    plt.colorbar(scatter, ax=ax, label='Geocoder Discrepancy (km)')
    plt.tight_layout()
    plt.savefig('results/eda_plots/21_geocoder_spatial_accuracy.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: results/eda_plots/21_geocoder_spatial_accuracy.png")

# ============================================================================
# 8. ADDITIONAL OSM FEATURES ANALYSIS
# ============================================================================

print("\n[8/9] Generating Additional OSM Feature Plots")
print("-"*70)

# Plot 25: Shop density spatial maps
if 'shop_1000' in df.columns and 'latitude' in df.columns and 'longitude' in df.columns:
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    distances = ['200', '500', '1000']
    colors = ['Blues', 'Greens', 'Reds']
    
    for idx, dist in enumerate(distances):
        col = f'shop_{dist}'
        if col in df.columns:
            scatter = axes[idx].scatter(df['longitude'], df['latitude'], 
                                       c=df[col], cmap=colors[idx], 
                                       alpha=0.6, s=10, edgecolors='none')
            axes[idx].set_xlabel('Longitude', fontsize=14)
            axes[idx].set_ylabel('Latitude', fontsize=14)
            axes[idx].set_title(f'Shop Density ({dist}m)')
            plt.colorbar(scatter, ax=axes[idx], label='Shop Count')
            axes[idx].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/eda_plots/25_shop_density_spatial.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: results/eda_plots/25_shop_density_spatial.png")

# Plot 26: Healthcare density spatial maps
if 'healthcare_1000' in df.columns and 'latitude' in df.columns and 'longitude' in df.columns:
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    for idx, dist in enumerate(distances):
        col = f'healthcare_{dist}'
        if col in df.columns:
            scatter = axes[idx].scatter(df['longitude'], df['latitude'], 
                                       c=df[col], cmap=colors[idx], 
                                       alpha=0.6, s=10, edgecolors='none')
            axes[idx].set_xlabel('Longitude', fontsize=14)
            axes[idx].set_ylabel('Latitude', fontsize=14)
            axes[idx].set_title(f'Healthcare Density ({dist}m)')
            plt.colorbar(scatter, ax=axes[idx], label='Healthcare Count')
            axes[idx].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/eda_plots/26_healthcare_density_spatial.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: results/eda_plots/26_healthcare_density_spatial.png")

# Plot 27: Education density spatial maps
if 'education_1000' in df.columns and 'latitude' in df.columns and 'longitude' in df.columns:
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    for idx, dist in enumerate(distances):
        col = f'education_{dist}'
        if col in df.columns:
            scatter = axes[idx].scatter(df['longitude'], df['latitude'], 
                                       c=df[col], cmap=colors[idx], 
                                       alpha=0.6, s=10, edgecolors='none')
            axes[idx].set_xlabel('Longitude', fontsize=14)
            axes[idx].set_ylabel('Latitude', fontsize=14)
            axes[idx].set_title(f'Education Density ({dist}m)')
            plt.colorbar(scatter, ax=axes[idx], label='Education Count')
            axes[idx].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/eda_plots/27_education_density_spatial.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: results/eda_plots/27_education_density_spatial.png")

# Plot 28: Parking density spatial maps
if 'parking_1000' in df.columns and 'latitude' in df.columns and 'longitude' in df.columns:
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    for idx, dist in enumerate(distances):
        col = f'parking_{dist}'
        if col in df.columns:
            scatter = axes[idx].scatter(df['longitude'], df['latitude'], 
                                       c=df[col], cmap=colors[idx], 
                                       alpha=0.6, s=10, edgecolors='none')
            axes[idx].set_xlabel('Longitude', fontsize=14)
            axes[idx].set_ylabel('Latitude', fontsize=14)
            axes[idx].set_title(f'Parking Density ({dist}m)')
            plt.colorbar(scatter, ax=axes[idx], label='Parking Count')
            axes[idx].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/eda_plots/28_parking_density_spatial.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: results/eda_plots/28_parking_density_spatial.png")

# Plot 29: New OSM features vs Price with correlations
if 'price_per_m2' in df.columns:
    new_features = []
    if 'shop_1000' in df.columns:
        new_features.append('shop_1000')
    if 'healthcare_1000' in df.columns:
        new_features.append('healthcare_1000')
    if 'education_1000' in df.columns:
        new_features.append('education_1000')
    
    if len(new_features) >= 2:
        n_cols = min(3, len(new_features))
        fig, axes = plt.subplots(1, n_cols, figsize=(6*n_cols, 5))
        if n_cols == 1:
            axes = [axes]
        
        for idx, feature in enumerate(new_features[:n_cols]):
            axes[idx].scatter(df[feature], df['price_per_m2'], alpha=0.3, s=5, c='steelblue')
            
            # Add trend line
            z = np.polyfit(df[feature], df['price_per_m2'], 1)
            p = np.poly1d(z)
            x_line = df[feature].sort_values()
            axes[idx].plot(x_line, p(x_line), "r--", lw=2)
            
            # Add correlation
            corr = df[[feature, 'price_per_m2']].corr().iloc[0,1]
            axes[idx].set_xlabel(f'{feature.replace("_", " ").title()} Count', fontsize=12)
            axes[idx].set_ylabel('Price per m2', fontsize=12)
            axes[idx].set_title(f'{feature.replace("_", " ").title()}\nr = {corr:.3f}', fontsize=14)
            axes[idx].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('results/eda_plots/29_new_osm_vs_price.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("Saved: results/eda_plots/29_new_osm_vs_price.png")

# Plot 30: Comparison box plots for new OSM features
new_osm_types = ['shop', 'healthcare', 'education', 'parking']
available_types = [t for t in new_osm_types if f'{t}_1000' in df.columns]

if len(available_types) >= 2:
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    axes = axes.flatten()
    
    for idx, osm_type in enumerate(available_types[:4]):
        data = []
        labels = []
        for dist in ['200', '500', '1000']:
            col = f'{osm_type}_{dist}'
            if col in df.columns:
                data.append(df[col].values)
                labels.append(f'{dist}m')
        
        if data:
            bp = axes[idx].boxplot(data, labels=labels, patch_artist=True)
            for patch in bp['boxes']:
                patch.set_facecolor('lightblue')
            axes[idx].set_title(f'{osm_type.title()} Density', fontsize=14)
            axes[idx].set_ylabel('Count', fontsize=12)
            axes[idx].grid(True, alpha=0.3)
    
    # Hide unused subplots
    for idx in range(len(available_types), 4):
        axes[idx].remove()
    
    plt.tight_layout()
    plt.savefig('results/eda_plots/30_new_osm_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: results/eda_plots/30_new_osm_comparison.png")

print("\n[9/9] Generating Summary Report")
print("-"*70)

report = f"""# Exploratory Data Analysis Summary

Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

## Dataset Overview

- **Shape**: {df.shape[0]:,} rows x {df.shape[1]} columns
- **Memory Usage**: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB
- **Missing Values**: {(df.isnull().sum() > 0).sum()} columns with missing data
- **Duplicates**: {df.duplicated().sum()} duplicate rows

## Target Variables

### Latitude
- Mean: {df['latitude'].mean():.4f}
- Std: {df['latitude'].std():.4f}
- Range: {df['latitude'].min():.4f} - {df['latitude'].max():.4f}

### Longitude
- Mean: {df['longitude'].mean():.4f}
- Std: {df['longitude'].std():.4f}
- Range: {df['longitude'].min():.4f} - {df['longitude'].max():.4f}

## Key Features

### Numerical Features
"""

if 'price_per_m2' in df.columns:
    report += f"""
- **Price per m2**: Mean={df['price_per_m2'].mean():.2f}, Median={df['price_per_m2'].median():.2f}
"""
if 'area' in df.columns:
    report += f"""
- **Area**: Mean={df['area'].mean():.2f}, Median={df['area'].median():.2f}
"""
if 'dist_to_center' in df.columns:
    report += f"""
- **Distance to center**: Mean={df['dist_to_center'].mean():.2f} km
"""

report += f"""
### Categorical Features
"""

if 'ward' in df.columns:
    report += f"""
- **Wards**: {df['ward'].nunique()} unique wards
"""
if 'posted_by' in df.columns:
    report += f"""
- **Posted by**: {df['posted_by'].nunique()} unique sources
"""

osm_cols = [col for col in df.columns if any(x in col for x in ['amenity_', 'building_', 'highway_'])]
if len(osm_cols) > 0:
    report += f"""
- **OSM features**: {len(osm_cols)} proximity features
    
### OSM Proximity Features

{len(osm_cols)} OpenStreetMap proximity features analyzed across multiple distance ranges (200m, 500m, 1000m).

Key insights:
"""

    if 'amenity_1000' in df.columns:
        report += f"""
- **Amenity density (1000m)**: Mean={df['amenity_1000'].mean():.1f} amenities nearby
"""
    if 'building_1000' in df.columns:
        report += f"""
- **Building density (1000m)**: Mean={df['building_1000'].mean():.1f} buildings nearby
"""
    if 'highway_1000' in df.columns:
        report += f"""
- **Highway density (1000m)**: Mean={df['highway_1000'].mean():.1f} highway segments nearby
"""

report += f"""

## Files Generated

All plots saved to: `results/eda_plots/`

1. 01_geographic_distribution.png
2. 02_price_per_m2_dist.png
3. 03_area_dist.png
4. 04_dist_to_center.png
5. 05_correlation_matrix.png
6. 06_price_vs_area.png
7. 07_price_vs_dist.png
8. 08_ward_centroids.png
9. 09_geocoder_discrepancy.png
10. 10_boxplots.png
11. 11_osm_distributions_grid.png
12. 12_osm_by_distance.png
13. 13_osm_spatial_density.png
14. 14_osm_correlation_heatmap.png
15. 15_price_by_ward_violin.png
16. 16_price_distance_trend.png
17. 17_listing_density_heatmap.png
18. 18_radial_distribution.png
19. 20_osm_vs_price.png
20. 21_geocoder_spatial_accuracy.png
21. 22_top_sellers.png
22. 23_price_by_distance_bins.png
23. 24_feature_variance.png

## Key Findings

1. Dataset contains {df.shape[0]:,} listings with complete geolocation data
2. {'Geographic coverage spans Hanoi metropolitan area' if 'ward' in df.columns else 'Geographic distribution available'}
3. {'Price shows spatial patterns' if 'price_per_m2' in df.columns and 'dist_to_center' in df.columns else 'Price data available'}
4. OSM features provide local context for geolocation prediction

## Next Steps

- Train baseline model to establish performance benchmark
- Analyze feature importance for geolocation prediction
- Explore advanced modeling techniques (ensemble, stacking)
"""

with open('results/eda_summary.md', 'w') as f:
    f.write(report)

print("Saved: results/eda_summary.md")

print("\n" + "="*70)
print("EDA COMPLETE")
print("="*70)

