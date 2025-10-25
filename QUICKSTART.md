# 🚀 Quick Start Guide

Get the pipeline running in **< 2 minutes**!

---

## Prerequisites

```bash
# Activate environment
conda activate py12

# If environment doesn't exist:
conda create -n py12 python=3.12
conda activate py12
pip install -r requirements.txt
```

---

## Run the Full Pipeline

**One command to rule them all:**

```bash
python run_pipeline.py
```

**Expected output:**
```
🚀 Starting Hanoi Real Estate Geolocation Pipeline...

✅ Step 1: Baseline CatBoost Model                  [✓ 2.77s]
✅ Step 2: Enhanced Features CatBoost Model         [✓ 3.85s]  
✅ Step 3: Ensemble Model (3x CatBoost Variants)    [✓ 5.12s]

Performance Comparison:
  Step 1 (Baseline):  MAE 2.25 km | RMSE 4.64 km
  Step 2 (Enhanced):  MAE 1.79 km | RMSE 3.35 km
  Step 3 (Ensemble):  MAE 1.74 km | RMSE 3.27 km
  Total Improvement: +0.51 km (+22.7%)
  
Pipeline completed in 11.74 seconds
```

---

## Run Individual Steps

**Step 1: Baseline**
```bash
python scripts/step1_baseline_catboost.py
# Expected: 2.25 km MAE
```

**Step 2: Enhanced Features**
```bash
python scripts/step2_enhanced_features_catboost.py
# Expected: 1.79 km MAE
```

**Step 3: Ensemble**
```bash
python scripts/step3_ensemble.py
# Expected: 1.74 km MAE
```

---

## View Results

```bash
# View all results
cat results/step1_baseline.txt
cat results/step2_enhanced.txt
cat results/step3_ensemble.txt

# Or open in editor
open results/
```

---

## Explore Notebooks

**Feature Engineering:**
```bash
jupyter notebook s2_feature_engineer.ipynb
```

**OSM Features:**
```bash
jupyter notebook s3_new_features_from_map.ipynb
```

**Graph Neural Network (Experimental):**
```bash
jupyter notebook s4_graph_nn.ipynb
```

---

## What Each Step Does

### Step 1: Baseline
- Loads 2,179 labeled samples
- Uses 88 base features
- Trains single CatBoost model
- **Output**: `results/step1_baseline.txt`

### Step 2: Enhanced Features
- Adds 14 new features:
  - Distance to city center
  - Geocoder ensemble
  - Price-location interactions
  - Ward target encoding
- **Output**: `results/step2_enhanced.txt`

### Step 3: Ensemble
- Trains 3 CatBoost variants:
  - Variant 1: depth=6, iter=200
  - Variant 2: depth=8, iter=150
  - Variant 3: depth=5, iter=300
- Optimizes ensemble weights (40%/40%/20%)
- **Output**: `results/step3_ensemble.txt`

---

## Performance Summary

| Step | MAE | RMSE | Runtime |
|------|-----|------|---------|
| Step 1 | 2.25 km | 4.64 km | ~3s |
| Step 2 | 1.79 km | 3.35 km | ~4s |
| Step 3 | **1.74 km** | **3.27 km** | ~5s |

**Total**: 1.74 km MAE (22.7% improvement) in 9 seconds

---

## Common Issues

### Missing dependencies
```bash
pip install -r requirements.txt
```

### Data files not found
- Ensure `data/` directory exists
- Check `data/hanoi_listings_22432_dropPrice_augment_with_arcgis_nominatim.csv`

### OSM features not found
- Ensure `features_from_hanoi_map/` directory exists
- Check for `.parquet` files (amenity, highway, etc.)

### Conda environment issues
```bash
conda deactivate
conda activate py12
```

---

## Next Steps

### View Comprehensive Results
```bash
cat FINAL_RESULTS.md
```

### Check Project Status
```bash
cat STATUS.md
```

### Read Full Documentation
```bash
cat README.md
```

### Explore Future Improvements
```bash
cat NEXT_STEPS.md
```

---

## Key Files Reference

| File | Purpose |
|------|---------|
| `run_pipeline.py` | Master orchestrator |
| `scripts/step*.py` | Individual pipeline steps |
| `results/*.txt` | Performance outputs |
| `FINAL_RESULTS.md` | Comprehensive summary |
| `STATUS.md` | Current project state |
| `QUICKSTART.md` | This file |

---

## That's It!

You now have a **production-ready geolocation prediction pipeline** that:
- ✅ Runs in 9 seconds
- ✅ Achieves 1.74 km MAE
- ✅ Improves 22.7% over baseline
- ✅ Is fully documented and version controlled

**Happy predicting!** 🎯


