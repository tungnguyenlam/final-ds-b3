# 🚨 CRITICAL FINDING: Data Leakage in Ward Target Encoding

**Date**: 2025-10-25  
**Severity**: HIGH - Invalidates all previous results  
**Credit**: User identified the issue

## The Problem

All previous experiments (Steps 2-8) used **target leakage** in the `add_ward_target_encoding()` function:

```python
# ❌ WRONG - Uses target variables as features!
ward_stats = train_df.groupby('ward').agg({
    'latitude': ['mean', 'std', 'count'],   # TARGET VARIABLE!
    'longitude': ['mean', 'std']             # TARGET VARIABLE!
})
```

This created features `ward_mean_lat` and `ward_mean_lon` that are **directly computed from the labels** we're trying to predict.

## Why This Is Leakage

**In production**:
- We receive a new listing with unknown location
- We want to predict `(latitude, longitude)`
- We **don't know** the true lat/lon yet!
- Therefore, we **cannot** use ward-level averages of lat/lon

**What happened**:
- Training: "Here's a property in Ward X, and Ward X's average location is (21.02, 105.85)"
- Model: "Oh, I'll just predict close to Ward X's average!"
- Result: Artificially inflated performance (1.41 km MAE)

## Impact Assessment

| Metric | With Leakage | Expected Without Leakage |
|--------|--------------|--------------------------|
| Step 4 MAE | 1.41 km | **~3-5 km** (estimate) |
| Feature Importance #1 | `ward_mean_lat` | `geocoded_lat_avg` |
| All results Step 2-8 | ❌ Invalid | Need re-run |

**Feature importance was dominated by leaky features**, hiding what actually drives predictions.

## Root Cause

The leakage was introduced in:
- `scripts/step2_enhanced_features_catboost.py` (initial implementation)
- Copied to all subsequent scripts (steps 3-8, exp1-6)

## The Fix

**✅ Correct Implementation** - Use NON-TARGET features only:

```python
def add_ward_target_encoding(train_df, test_df):
    """Ward encoding with NON-TARGET features (no leakage)"""
    ward_stats = train_df.groupby('ward').agg({
        'price_per_m2': ['mean', 'std'],    # ✅ OK - not the target
        'area': ['mean', 'std'],             # ✅ OK - not the target
        'amenity_500': ['sum']               # ✅ OK - derived feature
    })
    # ... rest of implementation
```

**Alternative**: Just use `ward` as a categorical feature and let CatBoost learn patterns.

## Action Items

### Immediate (High Priority)
- [x] Document the finding (this file)
- [ ] Fix `add_ward_target_encoding()` in ALL scripts
- [ ] Re-run Step 4 (hyperparameter tuning) to get **honest baseline**
- [ ] Re-run all experiments with fixed code
- [ ] Update all documentation with corrected results

### Scripts to Fix
- [ ] `scripts/step2_enhanced_features_catboost.py` ⚠️ Original source
- [ ] `scripts/step3_ensemble.py`
- [ ] `scripts/step4_hyperparameter_tuning.py`
- [ ] `scripts/step5_stacking.py`
- [ ] `scripts/step7_hierarchical.py`
- [ ] `scripts/step8_pseudo_labeling.py`
- [x] `scripts/exp1_feature_importance.py` ✅ Fixed
- [ ] `scripts/exp2_error_analysis.py`
- [ ] `scripts/exp3_external_data.py`
- [ ] `scripts/exp4_gnn_fixed.py`
- [ ] `scripts/exp5_pseudo_labeling_relaxed.py`
- [ ] `scripts/exp6_explainability.py`

### Re-Run Priority
1. **Step 4** - Get true baseline MAE (most critical)
2. **Exp 1** - See real feature importance
3. **Exp 2** - Understand real error patterns
4. **Exp 3** - Test if OSM features help without leakage

## Expected New Results

### Realistic Performance Estimates

Without ward target encoding leakage:
- **Baseline (Step 1)**: 2.39 km ✅ (no leakage, still valid)
- **Step 2-4 (fixed)**: **3-5 km** (estimate, need to verify)
- **With OSM features**: **2.5-4 km** (if helpful)

The **real challenge** is now visible - geocoding alone gives ~2.4 km, improvements need genuine features.

## Lessons Learned

1. **Always question suspicious performance** - 1.41 km was "too good"
2. **Feature importance is a red flag** - Target-derived features dominating = leakage
3. **Think about production** - "Would I have this feature at inference time?"
4. **Code review matters** - Leakage propagated through all scripts

## Silver Lining

This is **actually good news**:
- We caught it before production deployment
- Forces us to find **real** predictive features
- The experiments framework is still valuable
- Now we'll build an **honest** model

## References

- Original discussion: User comment on `add_ward_target_encoding()`
- Leakage definition: Using information from the target variable to create features
- Best practices: [Kaggle's guide to avoiding leakage](https://www.kaggle.com/code/alexisbcook/data-leakage)

---

**Next Step**: Fix all scripts and re-run to get honest performance metrics.

