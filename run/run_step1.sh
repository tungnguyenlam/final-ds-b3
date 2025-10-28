
#!/bin/bash

echo "Running Step 1 - 1: Enhanced Features LightGBM Model"
python scripts/step1_1_enhanced_features_lgbm.py
echo " "

echo "Running Step 1 - 2: Enhanced Features RandomForest Model"
python scripts/step1_2_enhanced_features_rf.py
echo " "

echo "Running Step 1 - 3: Enhanced Features CatBoost Model"
python scripts/step1_3_enhanced_features_catboost.py
echo " "

echo "Running Step 1 - 4: Enhanced Features XGBoost Model"
python scripts/step1_4_enhanced_features_xgboost.py
echo " "

echo "Step 1 complete"
