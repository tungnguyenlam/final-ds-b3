# Exploratory Data Analysis Summary

Generated: 2025-10-27 12:02:59

## Dataset Overview

- **Shape**: 2,179 rows x 120 columns
- **Memory Usage**: 2.15 MB
- **Missing Values**: 4 columns with missing data
- **Duplicates**: 0 duplicate rows

## Target Variables

### Latitude
- Mean: 21.0787
- Std: 0.1278
- Range: 20.5959 - 21.3817

### Longitude
- Mean: 105.7908
- Std: 0.0900
- Range: 105.0898 - 105.9706

## Key Features

### Numerical Features

- **Price per m2**: Mean=141.21, Median=96.88

- **Area**: Mean=95.37, Median=69.00

- **Distance to center**: Mean=15.85 km

### Categorical Features

- **Wards**: 50 unique wards

- **Posted by**: 372 unique sources

- **OSM features**: 9 proximity features
    
### OSM Proximity Features

9 OpenStreetMap proximity features analyzed across multiple distance ranges (200m, 500m, 1000m).

Key insights:

- **Amenity density (1000m)**: Mean=69.1 amenities nearby

- **Building density (1000m)**: Mean=739.2 buildings nearby

- **Highway density (1000m)**: Mean=543.9 highway segments nearby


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

1. Dataset contains 2,179 listings with complete geolocation data
2. Geographic coverage spans Hanoi metropolitan area
3. Price shows spatial patterns
4. OSM features provide local context for geolocation prediction

## Next Steps

- Train baseline model to establish performance benchmark
- Analyze feature importance for geolocation prediction
- Explore advanced modeling techniques (ensemble, stacking)
