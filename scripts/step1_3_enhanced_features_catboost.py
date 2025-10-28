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

# --- 3.3 For CatBoost (String Dtype) ---
print("\nProcessing data for CatBoost...")
X_train_cat = X_train_base.copy()
X_test_cat = X_test_base.copy()

for col in numerical_cols:
    median_val = X_train_cat[col].median()
    X_train_cat[col] = X_train_cat[col].fillna(median_val)
    X_test_cat[col] = X_test_cat[col].fillna(median_val)

for col in categorical_cols:
    X_train_cat[col] = X_train_cat[col].fillna('unknown').astype(str)
    X_test_cat[col] = X_test_cat[col].fillna('unknown').astype(str)
print(f"CatBoost features: {len(X_train_cat.columns)}")

# --- 4. Model Training ---
print("\nTraining models...")
catboost_model = CatBoostRegressor(random_seed=RANDOM_SEED, verbose=0, cat_features=categorical_cols)

multi_output_catboost = MultiOutputRegressor(estimator=catboost_model)

multi_output_catboost.fit(X_train_cat, y_train)
print("Training complete.")

# --- 5. Prediction & Ensembling ---
print("\nPredicting and ensembling...")
y_predict_catboost_test = multi_output_catboost.predict(X_test_cat)

y_predict_catboost_train = multi_output_catboost.predict(X_train_cat)

# --- 6. Evaluation ---
display_full_results("CatBoost - Enhanced Features", y_train, y_predict_catboost_train, y_test, y_predict_catboost_test)
