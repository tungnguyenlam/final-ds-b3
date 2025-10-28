#!/bin/bash

echo "Running Step 3 - 1: Hyperparameter search LightGBM"
python scripts/step3_1_search_ef_lgbm.py
echo " "

echo "Running Step 3 - 2: Hyperparameter search RandomForest"
python scripts/step3_2_search_ef_rf.py
echo " "

echo "Running Step 3 - 3: Hyperparameter search CatBoost"
python scripts/step3_3_search_ef_catboost.py
echo " "

echo "Running Step 3 - 4: Hyperparameter search XGBoost"
python scripts/step3_4_search_ef_xgboost.py
echo " "

echo "Step 3 complete"
