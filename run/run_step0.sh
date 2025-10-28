#!/bin/bash

echo "Running Step 0 - 1: Baseline LightGBM Model"
python scripts/step0_1_baseline_lgbm.py
echo " "

echo "Running Step 0 - 2: Baseline RandomForest Model"
python scripts/step0_2_baseline_rf.py
echo " "

echo "Running Step 0 - 3: Baseline CatBoost Model"
python scripts/step0_3_baseline_catboost.py
echo " "

echo "Running Step 0 - 4: Baseline XGBoost Model"
python scripts/step0_4_baseline_xgboost.py
echo " "

echo "Step 0 complete!"

