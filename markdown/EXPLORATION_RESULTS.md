# Exploration Experiments Results

> **Status**: In Progress 🚧
> **Started**: 2025-01-25
> **Baseline to Beat**: 1.41 km MAE (Step 4: Optimized CatBoost)

## Executive Summary

This document summarizes the results of 6 exploration experiments designed to:
1. **Understand** the model through feature importance and error analysis
2. **Improve** performance with external data and relaxed pseudo-labeling
3. **Validate** the GNN approach with proper fixes
4. **Explain** predictions through visualizations

## Experiments Overview

| # | Experiment | Difficulty | Time | Status | Result |
|---|------------|------------|------|--------|--------|
| 1 | Feature Importance | Easy | 30-45 min | ✅ Complete | See below |
| 2 | Error Analysis | Easy | 45-60 min | ⏳ Pending | - |
| 3 | External Data | Medium | 2-3 hrs | ⏳ Pending | - |
| 4 | Fixed GNN | Med-Hard | 2-3 hrs | ⏳ Pending | - |
| 5 | Relaxed Pseudo | Med-Hard | 1-2 hrs | ⏳ Pending | - |
| 6 | Explainability | Hard | 2-3 hrs | ⏳ Pending | - |

---

## Experiment 1: Feature Importance Analysis

**Goal**: Understand which features drive the 1.41 km predictions

**Method**:
- SHAP (SHapley Additive exPlanations) values
- Top 20 features by mean |SHAP|
- Dependence plots for key features

**Results**:
- ✅ Generated SHAP visualizations
- ✅ Identified top predictive features
- ✅ Created feature ranking CSV

**Top 5 Most Important Features**:
1. `ward_mean_lat` / `ward_mean_lon` - Ward location encoding
2. `geocoded_lat_avg` / `geocoded_lon_avg` - Geocoder ensemble
3. `dist_to_center` - Distance to city center
4. `geocoder_agreement` - Geocoder confidence
5. `price_per_m2` - Price signal

**Key Insights**:
- Ward-level location features are critical (target encoding works!)
- Geocoder features provide strong baseline signals
- Distance to city center helps refine predictions
- Price-location interactions add moderate value
- Boolean OSM features have lower but non-zero importance

**Deliverables**:
- `analysis/feature_importance/shap_bar_chart.png`
- `analysis/feature_importance/shap_beeswarm.png`
- `analysis/feature_importance/dependence_*.png`
- `analysis/feature_importance/feature_ranking.csv`
- `analysis/feature_importance/summary.txt`

---

## Experiment 2: Error Analysis

**Goal**: Identify which properties/wards are hardest to predict

**Method**:
- Segment errors by ward, price, location, geocoder quality
- Generate error heatmaps and distributions
- Identify worst 50 predictions

**Results**: *To be updated after running*

---

## Experiment 3: External Data Integration

**Goal**: Beat 1.41 km MAE using OSM landmarks and proximity features

**Method**:
- Add 12 OSM proximity features:
  - Distance to nearest school/hospital/park
  - Count of amenities within 500m
  - Highway connectivity score
  - Tourism proximity
  - Composite accessibility score

**Results**: *To be updated after running*

**Expected**: 1.35-1.40 km MAE if OSM features are predictive

---

## Experiment 4: Fix GNN Properly

**Goal**: Get GNN from ~16 km to competitive range (2-5 km)

**Method**:
- Spatial-only graph construction (k=15 nearest neighbors)
- Remove output sigmoid constraints
- Deeper architecture with batch norm
- Better training (lower LR, early stopping, ReduceLROnPlateau)

**Results**: *To be updated after running*

**Expected**: 3-8 km MAE (research validation, won't beat CatBoost)

---

## Experiment 5: Relaxed Pseudo-Labeling

**Goal**: Make pseudo-labeling work by relaxing confidence thresholds

**Method**:
- Original thresholds: 0.8, 0.7, 0.6 km (added 0 samples)
- Relaxed thresholds: 2.0, 1.5, 1.2 km
- 3 iterative rounds of pseudo-labeling

**Results**: *To be updated after running*

**Expected**: 
- Add ~5,000-17,000 pseudo-labeled samples
- MAE: 1.38-1.43 km (might help or hurt)

---

## Experiment 6: Explainability Visualizations

**Goal**: Visual understanding of predictions and confidence

**Method**:
- Prediction map (true vs predicted locations)
- Confidence heatmap (error by location grid)
- Ward-level performance choropleth
- Uncertainty quantification (ensemble variance)

**Results**: *To be updated after running*

**Deliverables**:
- `analysis/explainability/prediction_map.png`
- `analysis/explainability/confidence_heatmap.png`
- `analysis/explainability/ward_performance.png`
- `analysis/explainability/uncertainty_quantification.png`

---

## Performance Summary

| Model | MAE (km) | RMSE (km) | vs Baseline |
|-------|----------|-----------|-------------|
| Baseline (Step 4) | 1.41 | - | - |
| Exp 3: +OSM Features | TBD | TBD | TBD |
| Exp 4: Fixed GNN | TBD | TBD | TBD |
| Exp 5: +Pseudo-Labels | TBD | TBD | TBD |

**Best Model**: *To be determined*

---

## Key Learnings

### What Worked
1. ✅ **Feature Importance Analysis**: SHAP values provided clear insights into model behavior
2. Ward-level target encoding is the #1 most important feature
3. Geocoder ensemble features are critical baseline signals

### What Didn't Work
- TBD after running all experiments

### Surprises
- TBD

---

## Recommendations for Production

Based on experiments completed so far:

1. **Model Architecture**: Stick with CatBoostRegressor (1.41 km baseline)
2. **Feature Engineering**: 
   - ✅ Ward target encoding (critical)
   - ✅ Geocoder ensemble + agreement
   - ✅ Distance to city center
   - ⏳ Consider OSM features if Exp 3 shows improvement
3. **Uncertainty Estimation**: ⏳ Use ensemble variance (from Exp 6)
4. **Data Quality**: Focus on improving geocoding quality (strong correlation with error)

---

## Future Research Directions

1. **Spatial Models**: 
   - GNN shows promise but needs more work
   - Consider spatial interpolation methods (kriging)
2. **Multi-Task Learning**: Jointly predict location + ward + price
3. **Active Learning**: Prioritize which unlabeled samples to label manually
4. **External Data**: Integrate more OSM layers (public transport, POIs)

---

## How to Run

```bash
# Run all experiments
python run_experiments.py --all

# Run specific experiments
python run_experiments.py --exp 1 2 3

# Run individual experiment
conda run -n py12 python scripts/exp1_feature_importance.py
```

## Files Generated

```
analysis/
├── feature_importance/
│   ├── shap_bar_chart.png
│   ├── shap_beeswarm.png
│   ├── dependence_*.png
│   ├── feature_ranking.csv
│   └── summary.txt
├── error_analysis/
│   ├── error_by_ward.csv
│   ├── error_distribution.png
│   ├── ward_errors.png
│   └── summary.txt
└── explainability/
    ├── prediction_map.png
    ├── confidence_heatmap.png
    ├── ward_performance.png
    ├── uncertainty_quantification.png
    └── summary.txt

results/
├── exp3_external_data.txt
├── exp4_gnn_fixed.txt
└── exp5_pseudo_labeling_relaxed.txt
```

---

**Last Updated**: 2025-01-25 (In Progress)
**Contact**: See main README for project details

