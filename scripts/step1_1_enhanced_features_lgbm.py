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

# --- 3.2 For LightGBM (Category Dtype) ---
print("\nProcessing data for LightGBM...")
X_train_lgbm = X_train_base.copy()
X_test_lgbm = X_test_base.copy()

for col in categorical_cols:
    X_train_lgbm[col] = X_train_lgbm[col].fillna('unknown').astype('category')
    X_test_lgbm[col] = X_test_lgbm[col].fillna('unknown').astype('category')
    
X_train_lgbm.columns = [re.sub(r'[^A-Za-z0-9_]+', '_', col) for col in X_train_lgbm.columns]
X_test_lgbm.columns = [re.sub(r'[^A-Za-z0-9_]+', '_', col) for col in X_test_lgbm.columns]
print(f"LGBM features: {len(X_train_lgbm.columns)}")

# --- 4. Model Training ---
print("\nTraining models...")
lgbm_model = lgb.LGBMRegressor(random_state=RANDOM_SEED, n_jobs=N_JOBS_MODEL, force_col_wise=True)

multi_output_lgbm = MultiOutputRegressor(estimator=lgbm_model)

multi_output_lgbm.fit(X_train_lgbm, y_train)
print("Training complete.")

# --- 5. Prediction & Ensembling ---
print("\nPredicting and ensembling...")
y_predict_lgbm_test = multi_output_lgbm.predict(X_test_lgbm)

y_predict_lgbm_train = multi_output_lgbm.predict(X_train_lgbm)

# --- 6. Evaluation ---
display_full_results("LightGBM - Enhanced Features", y_train, y_predict_lgbm_train, y_test, y_predict_lgbm_test)
