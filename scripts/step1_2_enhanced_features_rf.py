import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.ensemble import RandomForestRegressor
import lightgbm as lgb
from haversine import haversine, Unit
import os
import re
from utils import *

# --- 1. Load Data ---
cwd = os.getcwd()
data_dir = os.path.join(cwd, 'data')
has_coordinate_df = pd.read_csv(os.path.join(data_dir, 'has_coordinate_df_with_gdf_features.csv'))
has_coordinate_df = has_coordinate_df.drop(columns = ['link', 'listing_id', 'vip_status', 'posted_time_ago', 'image_url', 'price_value_in_b'])
print(has_coordinate_df.shape)
print(has_coordinate_df.columns.tolist())

df_test = has_coordinate_df.sample(500, random_state=42).copy()
df_train = has_coordinate_df[~has_coordinate_df.index.isin(df_test.index)]

# --- 2. Define Features & Targets ---
targets = ['latitude', 'longitude']
features = [col for col in has_coordinate_df.columns if col not in targets]

X_train_base = df_train[features].copy()
y_train = df_train[targets]
X_test_base = df_test[features].copy()
y_test = df_test[targets]

categorical_cols = ['project_name', 'posted_by', 'street', 'commune', 'ward', 'city']
numerical_cols = [col for col in features if col not in categorical_cols]

# --- 3. Preprocessing for Each Model ---

# --- 3.1 For RandomForest (One-Hot Encoding) ---
print("Processing data for RandomForest...")
X_train_rf = X_train_base.copy()
X_test_rf = X_test_base.copy()

for col in numerical_cols:
    median_val = X_train_rf[col].median()
    X_train_rf[col] = X_train_rf[col].fillna(median_val)
    X_test_rf[col] = X_test_rf[col].fillna(median_val)

X_train_rf[categorical_cols] = X_train_rf[categorical_cols].fillna('unknown').astype(str)
X_test_rf[categorical_cols] = X_test_rf[categorical_cols].fillna('unknown').astype(str)

X_train_ohe = pd.get_dummies(X_train_rf, columns=categorical_cols, dummy_na=False)
X_test_ohe = pd.get_dummies(X_test_rf, columns=categorical_cols, dummy_na=False)

final_cols = X_train_ohe.columns.union(X_test_ohe.columns)
X_train_rf = X_train_ohe.reindex(columns=final_cols, fill_value=0)
X_test_rf = X_test_ohe.reindex(columns=final_cols, fill_value=0)
print(f"RF features: {len(X_train_rf.columns)}")

# --- 4. Model Training ---
print("\nTraining models...")
rf_model = RandomForestRegressor(random_state=RANDOM_SEED, n_jobs=N_JOBS_MODEL)

multi_output_rf = MultiOutputRegressor(estimator=rf_model)

multi_output_rf.fit(X_train_rf, y_train)
print("Training complete.")

# --- 5. Prediction & Ensembling ---
print("\nPredicting and ensembling...")
y_predict_rf_test = multi_output_rf.predict(X_test_rf)

y_predict_rf_train = multi_output_rf.predict(X_train_rf)

# --- 6. Evaluation ---
display_full_results("RandomForest - Enhanced Features", y_train, y_predict_rf_train, y_test, y_predict_rf_test)
