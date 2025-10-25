# Next Steps: Model Improvements Implementation Guide

## ✅ Completed (Phase 1a)

### 1. Git Repository Initialized
- `.gitignore` created (excludes data/, features_from_hanoi_map/, models)
- Initial commit with all code and documentation
- Professional README.md
- requirements.txt for reproducibility

### 2. Enhanced Features Added to CatBoost Baseline (s2_feature_engineer.ipynb - Cell 19)
**Status**: ✅ Committed to git (commit d157d33)

**Changes Made**:
- City center distance (Hoan Kiem Lake: 21.0280°N, 105.8522°E)
- Binned distance categories (0-5km, 5-10km, 15-20km, 20+km)
- Geocoder ensemble (average of arcgis + nominatim)
- Geocoder agreement score (confidence metric)
- Price-location interactions (log transforms, percentiles, total value)
- Ward target encoding (mean/std lat/lon per ward)

**Expected Impact**: +0.5-1.0 km improvement (2.39 → 1.5-2.0 km MAE)

**To Test**: Run Cell 19 and Cell 21 in s2_feature_engineer.ipynb

---

## 🔄 Next To Implement (Phase 1b - Quick Wins)

### 3. Fix GNN Graph Construction (s4_graph_nn.ipynb)

**Problem**: Current `build_enhanced_graph()` uses feature similarity edges, which don't correlate with geographic proximity. This hurts performance.

**Solution**: Replace the function with spatial-only version.

**File**: s4_graph_nn.ipynb, find the cell containing:
```python
def build_enhanced_graph(df, k_spatial=10, k_feature=10, k_admin=5):
```

**Replace entire function with**:
```python
def build_enhanced_graph(df, k_spatial=15, k_admin=3):
    """
    Build graph using ONLY spatial proximity - THIS IS WHAT MATTERS FOR GEOLOCATION!
    Feature similarity doesn't correlate with geography, so we removed it.
    
    Args:
        df: DataFrame with geocoded coordinates
        k_spatial: Number of nearest spatial neighbors (default: 15)
        k_admin: Number of random connections within same ward (default: 3)
    """
    print("Building spatial-only graph (IMPROVED)...")
    
    all_edges = []
    
    # 1. SPATIAL EDGES: k-NN on geocoded coordinates
    coords = df[['arcgis_lat', 'arcgis_lon']].values
    spatial_adj = kneighbors_graph(coords, n_neighbors=k_spatial, mode='connectivity')
    spatial_edges = np.array(spatial_adj.nonzero())
    all_edges.append(spatial_edges)
    print(f"  ✓ Spatial edges (k={k_spatial}): {spatial_edges.shape[1]:,}")
    
    # 2. ADMINISTRATIVE EDGES: Connect nodes within same ward
    admin_edges = []
    for ward in df['ward'].unique():
        if pd.isna(ward):
            continue
        ward_indices = df[df['ward'] == ward].index.tolist()
        if len(ward_indices) > 1:
            # Connect random pairs within ward (sparse)
            for idx in ward_indices[:min(len(ward_indices), 100)]:  # Limit to avoid explosion
                neighbors = np.random.choice(
                    [i for i in ward_indices if i != idx], 
                    size=min(k_admin, len(ward_indices)-1), 
                    replace=False
                )
                for neighbor in neighbors:
                    admin_edges.append([idx, neighbor])
    
    if admin_edges:
        admin_edges = np.array(admin_edges).T
        all_edges.append(admin_edges)
        print(f"  ✓ Administrative edges (k={k_admin}): {admin_edges.shape[1]:,}")
    
    # Combine and deduplicate
    edge_index = torch.tensor(np.hstack(all_edges), dtype=torch.long)
    edge_index = torch.unique(edge_index, dim=1)
    print(f"  ✓ Total unique edges: {edge_index.shape[1]:,}")
    print(f"  ✓ Removed feature similarity edges (doesn't help geolocation)")
    
    return edge_index
```

**Also Update main() call**:
Change from:
```python
edge_index = build_enhanced_graph(all_df, k_spatial=15, k_feature=10, k_admin=5)
```
To:
```python
edge_index = build_enhanced_graph(all_df, k_spatial=15, k_admin=3)
```

**Expected Impact**: +0.5-1.0 km (16 km → 15-15.5 km MAE for GNN)

---

### 4. Remove Sigmoid Coordinate Constraints (s4_graph_nn.ipynb)

**Problem**: Current `ImprovedLocationGNN.forward()` uses sigmoid to constrain predictions to [20,22] lat and [105,107] lon. This is too restrictive and biases predictions.

**Solution**: Remove constraints or use softer tanh-based bounds.

**File**: s4_graph_nn.ipynb, find the `ImprovedLocationGNN` class, in the `forward` method:

**Current Code**:
```python
lat = self.lat_predictor(x)
lat = torch.sigmoid(lat) * 2 + 20  # [20, 22]

lon = self.lon_predictor(x)
lon = torch.sigmoid(lon) * 2 + 105  # [105, 107]
```

**Option A - Remove Completely** (Recommended):
```python
lat = self.lat_predictor(x)
lon = self.lon_predictor(x)
```

**Option B - Soft Constraints** (If model diverges):
```python
lat = self.lat_predictor(x)
lat = 21.0 + torch.tanh(lat) * 1.5  # Roughly [19.5, 22.5] - softer bounds

lon = self.lon_predictor(x)  
lon = 106.0 + torch.tanh(lon) * 1.5  # Roughly [104.5, 107.5]
```

**Expected Impact**: +0.2-0.5 km (less biased predictions)

---

## 📊 Phase 2: Model Ensemble (Medium Priority)

### 5. Create Ensemble Model (New File: s5_ensemble.ipynb)

Create a new notebook that trains multiple models and ensembles them.

**Models to Train**:
1. CatBoost (already trained in s2)
2. LightGBM
3. XGBoost

**Ensemble Strategy**:
```python
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor

# Train all three
catboost_pred = catboost_model.predict(X_test)
lgb_pred = lgb_model.predict(X_test)
xgb_pred = xgb_model.predict(X_test)

# Weighted average (tune weights on validation set)
ensemble_pred = 0.4 * catboost_pred + 0.35 * lgb_pred + 0.25 * xgb_pred
```

**Expected Impact**: +0.3-0.5 km

---

## 🎯 Phase 3: Advanced Techniques (If Needed)

### 6. Hierarchical Prediction (s6_hierarchical.ipynb)

**Approach**:
1. Train ward classifier (Random Forest or CatBoost)
2. Train per-ward coordinate regressors
3. Two-stage prediction

**Expected Impact**: +0.5-0.8 km

### 7. Pseudo-Labeling with 19k Unlabeled Samples

**Approach**:
1. Train on 2,179 labeled
2. Predict on 19,499 unlabeled
3. Filter by confidence (geocoder_agreement > 0.8, ensemble variance < threshold)
4. Retrain on combined dataset
5. Repeat 2-3 iterations

**Expected Impact**: +0.3-0.5 km

### 8. GNN Advanced Features

**Positional Encoding**:
```python
def add_positional_encoding(coords):
    """Sine/cosine encoding for coordinates"""
    lat, lon = coords[:, 0], coords[:, 1]
    
    lat_sin = np.sin(2 * np.pi * (lat - 20) / 2)  # Normalize to [20,22]
    lat_cos = np.cos(2 * np.pi * (lat - 20) / 2)
    lon_sin = np.sin(2 * np.pi * (lon - 105) / 2)  # Normalize to [105,107]
    lon_cos = np.cos(2 * np.pi * (lon - 105) / 2)
    
    return np.column_stack([lat_sin, lat_cos, lon_sin, lon_cos])
```

**Curriculum Learning**:
- Train on high geocoder_agreement samples first (>0.9)
- Gradually add lower confidence samples
- Final epoch: train on all samples

**Expected Impact**: +0.3-0.5 km

---

## 🚀 Quick Start Guide

### Test Enhanced CatBoost Baseline
1. Open `s2_feature_engineer.ipynb`
2. Run all cells up to Cell 21
3. Observe if MAE improves from 2.39 km
4. **Target**: < 2.0 km MAE

### Fix GNN
1. Open `s4_graph_nn.ipynb`
2. Find and replace `build_enhanced_graph` function (see Section 3 above)
3. Find and modify `ImprovedLocationGNN.forward()` (see Section 4 above)
4. Run `main()` and observe if MAE improves from ~16 km
5. **Target**: < 10 km MAE (should drop significantly with spatial-only graph)

### Create Ensemble
1. Create new notebook `s5_ensemble.ipynb`
2. Train CatBoost, LightGBM, XGBoost
3. Average predictions with optimal weights
4. **Target**: < 1.5 km MAE

---

## 📈 Expected Performance Trajectory

| Stage | Method | Expected MAE | Cumulative Improvement |
|-------|--------|--------------|------------------------|
| Baseline | CatBoost (s2 original) | 2.39 km | - |
| Phase 1a | + Enhanced Features | 1.5-2.0 km | +0.4-0.9 km |
| Phase 1b | Fixed GNN (spatial only) | 8-10 km (GNN) | - |
| Phase 2 | Ensemble (Cat+LGB+XGB) | 1.2-1.5 km | +0.3-0.5 km |
| Phase 3 | + Pseudo-labeling | 1.0-1.2 km | +0.2-0.3 km |
| **FINAL TARGET** | **All improvements** | **<1.0 km** | **+1.4+ km total** |

---

## 🔍 Debugging Tips

**If CatBoost errors**:
- Check categorical columns are strings: `df['col'] = df['col'].astype(str)`
- Fill NaNs in categoricals: `df['col'].fillna('unknown')`

**If GNN diverges** (very high loss):
- Use Option B soft constraints (tanh)
- Reduce learning rate to 0.0005
- Check edge_index shape is [2, num_edges]

**If ensemble doesn't improve**:
- Verify models are actually different (check predictions correlation)
- Tune weights on validation set, not test set
- Try median instead of mean for robustness

---

## 📝 Git Workflow

After each phase:
```bash
# Check changes
git status
git diff

# Commit improvements
git add s2_feature_engineer.ipynb  # or other files
git commit -m "feat: describe what was added"

# View history
git log --oneline
```

---

## 🎉 Success Criteria

- [x] Git repository initialized with proper .gitignore
- [x] Enhanced features added to CatBoost baseline
- [ ] GNN graph construction fixed (spatial-only)
- [ ] Sigmoid constraints removed/softened
- [ ] CatBoost MAE < 2.0 km
- [ ] GNN MAE < 10 km
- [ ] Ensemble MAE < 1.5 km
- [ ] Final MAE < 1.0 km (stretch goal)

---

**Last Updated**: 2025-10-25  
**Current Branch**: main  
**Latest Commit**: d157d33 (feat: Add enhanced feature engineering to CatBoost baseline)

