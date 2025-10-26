#!/bin/bash

echo "Running Step 1: Baseline CatBoost Model"
python scripts/step1_baseline_catboost.py

echo "Running Step 2: Enhanced Features CatBoost Model"
python scripts/step2_enhanced_features_catboost.py

echo "Running Step 3: Ensemble Model"
python scripts/step3_ensemble.py

echo "Running Step 4: Hyperparameter Optimization"
python scripts/step4_hyperparameter_tuning.py

echo "Running Step 5: Stacking Meta-Model"
python scripts/step5_stacking.py

echo "Running Step 7: Hierarchical Prediction"
python scripts/step7_hierarchical.py

echo "Running Step 8: Pseudo-Labeling"
python scripts/step8_pseudo_labeling.py

echo "Pipeline complete!"
