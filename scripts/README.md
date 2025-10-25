# Pipeline Scripts

This directory contains the step-by-step pipeline for geolocation prediction.

## Scripts

### Step 1: Baseline Model
**File**: `step1_baseline_catboost.py`  
**Description**: Original CatBoost model with 68 features  
**Expected Output**: MAE ~2.39 km  

### Step 2: Enhanced Features
**File**: `step2_enhanced_features_catboost.py`  
**Description**: CatBoost with 102 features (added 13 new features)  
**Expected Output**: MAE ~1.79 km (25% improvement)  

**New Features**:
- City center distance + bins
- Geocoder ensemble (arcgis + nominatim)
- Price-location interactions
- Ward target encoding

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
```

## Outputs

Results are saved to `results/` directory:
- `step1_baseline.txt` - Baseline performance metrics
- `step2_enhanced.txt` - Enhanced model metrics with improvement stats

