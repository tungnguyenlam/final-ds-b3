#!/bin/bash

echo "Running Step 2 - 1: Ensemble Baseline"
python scripts/step2_1_ensemble_baseline.py
echo " "

echo "Running Step 2 - 2: Ensemble Enhanced Features"
python scripts/step2_2_ensemble_enhanced_features.py
echo " "

echo "Step 2 complete"
