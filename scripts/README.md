# Pipeline Scripts

This directory contains the step-by-step pipeline for geolocation prediction.

## Scripts

### Step 1: Baseline Model
**File**: `step1_baseline_catboost.py`  
**Description**: Original CatBoost model with 88 features  
**Expected Output**: MAE ~2.25 km  
**Runtime**: ~3 seconds

### Step 2: Enhanced Features
**File**: `step2_enhanced_features_catboost.py`  
**Description**: CatBoost with 102 features (added 14 new features)  
**Expected Output**: MAE ~1.79 km (20.4% improvement)  
**Runtime**: ~4 seconds

**New Features Added**:
- City center distance + bins
- Geocoder ensemble (arcgis + nominatim average)
- Geocoder agreement score
- Price-location interactions (log transforms, percentiles)
- Ward target encoding (mean/std coordinates per ward)

### Step 3: Ensemble Model
**File**: `step3_ensemble.py`  
**Description**: Ensemble of 3 CatBoost variants with different hyperparameters  
**Expected Output**: MAE ~1.74 km (22.7% total improvement)  
**Runtime**: ~5 seconds

**Model Variants**:
- CatBoost-1: depth=6, iterations=200 (1.79 km)
- CatBoost-2: depth=8, iterations=150 (1.78 km)
- CatBoost-3: depth=5, iterations=300 (1.96 km)
- Ensemble: Optimized weights 40%/40%/20% (1.74 km)

## Running the Pipeline

### Run All Steps
```bash
conda activate py12
python run_pipeline.py
```

### Run Individual Steps
```bash
conda activate py12
python scripts/step1_baseline_catboost.py
python scripts/step2_enhanced_features_catboost.py
python scripts/step3_ensemble.py
```

## Outputs

Results are saved to `results/` directory:
- `step1_baseline.txt` - Baseline performance metrics
- `step2_enhanced.txt` - Enhanced model metrics with improvement stats
- `step3_ensemble.txt` - Ensemble model metrics and optimal weights

## Performance Summary

| Step | MAE | RMSE | Improvement |
|------|-----|------|-------------|
| Step 1 (Baseline) | 2.25 km | 4.64 km | - |
| Step 2 (Enhanced) | 1.79 km | 3.35 km | +20.4% |
| Step 3 (Ensemble) | 1.74 km | 3.27 km | +22.7% |

**Total Pipeline Runtime**: ~9 seconds

