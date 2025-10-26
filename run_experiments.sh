#!/bin/bash

echo "Running Experiment 1: Feature Importance"
python scripts/exp1_feature_importance.py

echo "Running Experiment 2: Error Analysis"
python scripts/exp2_error_analysis.py

echo "Running Experiment 3: External Data Integration"
python scripts/exp3_external_data.py

echo "Experiments complete!"
