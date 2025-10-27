#!bin/bash

echo "Running s1_select_features.py"
python s1_select_features.py

echo "Running s2_feature_engineer.py"
python s2_feature_engineer.py

echo "Running s3_new_features_from_map.py"
python s3_new_features_from_map.py

echo "Running s4_eda.py"
python s4_eda.py

echo "Running s5_map_plots.py"
python s5_map_plots.py