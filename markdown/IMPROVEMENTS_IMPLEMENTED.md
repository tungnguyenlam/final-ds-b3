# Geolocation Model Improvements - Implementation Summary

## Status: Phase 1 (Quick Wins) - Ready for Execution

### Completed
1. ✅ Created improvement plan with comprehensive strategy
2. ✅ WeightedHaversineLoss implemented in GNN (s4_graph_nn.ipynb)
3. ✅ Enhanced metrics display in GNN training
4. ✅ Prepared feature engineering functions

### Ready to Implement

#### 1. Enhanced Feature Engineering (improved_baseline.py)
Add to **s2_feature_engineer.ipynb** after data loading:

```python
# ============================================================================
# QUICK WIN #1: Enhanced Feature Engineering
# ============================================================================

# Hanoi city center (Hoan Kiem Lake)
CITY_CENTER_LAT = 21.0280
CITY_CENTER_LON = 105.8522

def add_city_center_distance(df, use_geocoded=False):
    """Add distance to Hanoi city center - captures centrality"""
    if use_geocoded:
        df['geocoded_lat'] = (df['arcgis_lat'] + df['nominatim_lat']) / 2
        df['geocoded_lon'] = (df['arcgis_lon'] + df['nominatim_lon']) / 2
        coords = df[['geocoded_lat', 'geocoded_lon']].values
    else:
        coords = df[['latitude', 'longitude']].values
    
    df['dist_to_center'] = [
        haversine((CITY_CENTER_LAT, CITY_CENTER_LON), (lat, lon), unit=Unit.KILOMETERS)
        for lat, lon in coords
    ]
    
    # Binned distance for non-linear patterns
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
            for row in df.itertuples()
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
    
    # Fill missing with overall mean
    for df in [train_df, test_df]:
        df['ward_mean_lat'].fillna(train_df['latitude'].mean(), inplace=True)
        df['ward_mean_lon'].fillna(train_df['longitude'].mean(), inplace=True)
        df['ward_std_lat'].fillna(0.01, inplace=True)
        df['ward_std_lon'].fillna(0.01, inplace=True)
        df['ward_sample_count'].fillna(1, inplace=True)
    
    return train_df, test_df

# Apply features
print("Adding enhanced features...")
has_coordinate_df = add_city_center_distance(has_coordinate_df, use_geocoded=False)
has_coordinate_df = add_geocoder_features(has_coordinate_df)
has_coordinate_df = add_price_location_interactions(has_coordinate_df)
print(f"✓ Enhanced features added! Total columns: {len(has_coordinate_df.columns)}")
```

#### 2. Fix GNN Graph Construction (s4_graph_nn.ipynb)
Replace the current `build_enhanced_graph` function:

```python
def build_spatial_graph_only(df, k_neighbors=15):
    """
    Build graph using ONLY spatial proximity - this is what matters for geolocation!
    Previous approach used feature similarity which doesn't correlate with geography.
    """
    print("Building spatial-only graph...")
    
    # Use geocoded coordinates for ALL nodes
    coords = df[['arcgis_lat', 'arcgis_lon']].values
    
    # Build k-NN graph on spatial proximity ONLY
    from sklearn.neighbors import kneighbors_graph
    spatial_adj = kneighbors_graph(coords, n_neighbors=k_neighbors, mode='connectivity')
    spatial_edges = np.array(spatial_adj.nonzero())
    
    print(f"  Spatial edges: {spatial_edges.shape[1]}")
    
    # Optional: Add administrative edges (same ward)
    admin_edges = []
    for ward in df['ward'].unique():
        if pd.isna(ward):
            continue
        ward_indices = df[df['ward'] == ward].index.tolist()
        if len(ward_indices) > 1:
            # Connect random pairs within ward
            for idx in ward_indices[:min(len(ward_indices), 50)]:  # Limit connections
                neighbors = np.random.choice(
                    [i for i in ward_indices if i != idx],
                    size=min(3, len(ward_indices)-1),
                    replace=False
                )
                for neighbor in neighbors:
                    admin_edges.append([idx, neighbor])
    
    if admin_edges:
        admin_edges = np.array(admin_edges).T
        all_edges = np.hstack([spatial_edges, admin_edges])
        print(f"  Administrative edges: {admin_edges.shape[1]}")
    else:
        all_edges = spatial_edges
    
    edge_index = torch.tensor(all_edges, dtype=torch.long)
    edge_index = torch.unique(edge_index, dim=1)
    print(f"  Total unique edges: {edge_index.shape[1]}")
    
    return edge_index
```

#### 3. Remove Sigmoid Constraints from GNN
In `ImprovedLocationGNN` forward method, change:

```python
# OLD (constrained):
lat = self.lat_predictor(x)
lat = torch.sigmoid(lat) * 2 + 20  # [20, 22]

lon = self.lon_predictor(x)
lon = torch.sigmoid(lon) * 2 + 105  # [105, 107]

# NEW (unconstrained - let model learn):
lat = self.lat_predictor(x)
lon = self.lon_predictor(x)
```

Or use softer constraints:
```python
# Soft constraints using tanh (allows going slightly outside)
lat = self.lat_predictor(x)
lat = 21.0 + torch.tanh(lat) * 1.5  # Roughly [19.5, 22.5]

lon = self.lon_predictor(x)  
lon = 106.0 + torch.tanh(lon) * 1.5  # Roughly [104.5, 107.5]
```

## Expected Improvements

### Phase 1 Impact (Quick Wins)
- **City center distance**: +0.2-0.4 km (central areas easier to predict)
- **Ward target encoding**: +0.3-0.5 km (strong geographic clustering)
- **Geocoder ensemble**: +0.1-0.2 km (better initial guesses)
- **Fixed GNN graph**: +0.5-1.0 km (proper spatial structure)
- **Removed constraints**: +0.2-0.5 km (less biased predictions)

**Total Expected**: 1.3-2.6 km improvement
**Target**: 2.76 km → 1.0-1.5 km MAE

### Next Steps (Medium Priority)
1. **Ensemble Models** - Train CatBoost + LightGBM + XGBoost, average predictions
2. **Hierarchical Prediction** - Predict ward first (classification), then coordinates within ward
3. **Pseudo-labeling** - Use 19k unlabeled samples with high-confidence predictions

### Advanced (If Needed)
1. **Positional Encoding** - Add sine/cosine coordinate encoding to GNN
2. **Curriculum Learning** - Train on easy samples first
3. **Two-stage Refinement** - Coarse→Fine prediction

## How to Execute

### Option A: Run improved_baseline.py
```bash
cd "/path/to/project"
python improved_baseline.py
```

### Option B: Add to Notebooks
1. Copy feature engineering functions to s2_feature_engineer.ipynb
2. Run after data loading, before model training
3. Update feature list to include new columns
4. Train CatBoost with enhanced features

### Option C: Update GNN (s4_graph_nn.ipynb)
1. Replace `build_enhanced_graph` with `build_spatial_graph_only`
2. Remove sigmoid constraints from forward()
3. Retrain and compare results

## Monitoring Progress

Track improvements with this table:

| Approach | MAE (km) | RMSE (km) | Improvement |
|----------|----------|-----------|-------------|
| Baseline (s2) | 2.76 | 5.16 | - |
| + Enhanced Features | ? | ? | ? |
| + Fixed GNN | ? | ? | ? |
| + Ensemble | ? | ? | ? |
| **Target** | **<1.5** | **<3.0** | **>1.26 km** |

## Files Created
1. `improved_baseline.py` - Standalone script with all improvements
2. `IMPROVEMENTS_IMPLEMENTED.md` - This file
3. Enhanced `s4_graph_nn.ipynb` - Already has WeightedHaversineLoss

## Next Action
Run the improvements and measure impact! Start with the quick wins, then proceed to ensemble and hierarchical approaches if needed.

