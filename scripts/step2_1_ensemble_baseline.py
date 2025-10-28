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
from xgboost import XGBRegressor

# --- 1. Load Data ---
cwd = os.getcwd()
data_dir = os.path.join(cwd, 'data')
has_coordinate_df = pd.read_csv(os.path.join(data_dir, 'has_coordinate_df_with_gdf_features.csv'), low_memory=False)

df_test = has_coordinate_df.sample(500, random_state=42).copy()
df_train = has_coordinate_df[~has_coordinate_df.index.isin(df_test.index)]

# --- 2. Define Features & Targets ---
features = [
    'area', 'price_per_m2', 'project_name', 'posted_by', 'arcgis_lat',
    'arcgis_lon', 'nominatim_lat', 'nominatim_lon', 'geocoder_discrepancy_log',
    'ward_centroid_distance_log', 'street', 'commune', 'ward', 'city',
]
targets = ['latitude', 'longitude']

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

# --- 3.2 For LightGBM (Category Dtype) ---
print("\nProcessing data for LightGBM...")
X_train_lgbm = X_train_base.copy()
X_test_lgbm = X_test_base.copy()

# for col in numerical_cols:
#     median_val = X_train_lgbm[col].median()
#     X_train_lgbm[col] = X_train_lgbm[col].fillna(median_val)
#     X_test_lgbm[col] = X_test_lgbm[col].fillna(median_val)

for col in categorical_cols:
    X_train_lgbm[col] = X_train_lgbm[col].fillna('unknown').astype('category')
    X_test_lgbm[col] = X_test_lgbm[col].fillna('unknown').astype('category')
    
X_train_lgbm.columns = [re.sub(r'[^A-Za-z0-9_]+', '_', col) for col in X_train_lgbm.columns]
X_test_lgbm.columns = [re.sub(r'[^A-Za-z0-9_]+', '_', col) for col in X_test_lgbm.columns]
print(f"LGBM features: {len(X_train_lgbm.columns)}")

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

# --- 3.4 For XGBoost (One-Hot Encoding) ---
print("Processing data for XGBoost...")
X_train_xgb = X_train_base.copy()
X_test_xgb = X_test_base.copy()

# Impute numerical columns
for col in numerical_cols:
    median_val = X_train_xgb[col].median()
    X_train_xgb[col] = X_train_xgb[col].fillna(median_val)
    X_test_xgb[col] = X_test_xgb[col].fillna(median_val)

# Impute and one-hot encode categorical columns
X_train_xgb[categorical_cols] = X_train_xgb[categorical_cols].fillna('unknown').astype(str)
X_test_xgb[categorical_cols] = X_test_xgb[categorical_cols].fillna('unknown').astype(str)

X_train_ohe = pd.get_dummies(X_train_xgb, columns=categorical_cols, dummy_na=False)
X_test_ohe = pd.get_dummies(X_test_xgb, columns=categorical_cols, dummy_na=False)

# Align columns to ensure consistency
final_cols = X_train_ohe.columns.union(X_test_ohe.columns)
X_train_xgb = X_train_ohe.reindex(columns=final_cols, fill_value=0)
X_test_xgb = X_test_ohe.reindex(columns=final_cols, fill_value=0)
print(f"XGBoost features after OHE: {len(X_train_xgb.columns)}")

# --- 4. Model Training ---
print("\nTraining models...")
rf_model = RandomForestRegressor(random_state=RANDOM_SEED, n_jobs=N_JOBS_MODEL)
lgbm_model = lgb.LGBMRegressor(random_state=RANDOM_SEED, n_jobs=N_JOBS_MODEL, force_col_wise=True)
catboost_model = CatBoostRegressor(random_seed=RANDOM_SEED, verbose=0, cat_features=categorical_cols)
xgboost_model = XGBRegressor(random_state=RANDOM_SEED, n_jobs=N_JOBS_MODEL)

multi_output_rf = MultiOutputRegressor(estimator=rf_model)
multi_output_lgbm = MultiOutputRegressor(estimator=lgbm_model)
multi_output_catboost = MultiOutputRegressor(estimator=catboost_model)
multi_output_xgboost = MultiOutputRegressor(estimator=xgboost_model)

multi_output_rf.fit(X_train_rf, y_train)
multi_output_lgbm.fit(X_train_lgbm, y_train)
multi_output_catboost.fit(X_train_cat, y_train)
multi_output_xgboost.fit(X_train_xgb, y_train)
print("Training complete.")

# --- 5. Prediction & Ensembling ---
print("\nPredicting and ensembling...")
y_predict_rf_test = multi_output_rf.predict(X_test_rf)
y_predict_lgbm_test = multi_output_lgbm.predict(X_test_lgbm)
y_predict_catboost_test = multi_output_catboost.predict(X_test_cat)
y_predict_xgboost_test = multi_output_xgboost.predict(X_test_xgb)
y_predict_test = (y_predict_rf_test + y_predict_lgbm_test + y_predict_catboost_test + y_predict_xgboost_test) / 4

y_predict_rf_train = multi_output_rf.predict(X_train_rf)
y_predict_lgbm_train = multi_output_lgbm.predict(X_train_lgbm)
y_predict_catboost_train = multi_output_catboost.predict(X_train_cat)
y_predict_xgboost_train = multi_output_xgboost.predict(X_train_xgb)
y_predict_train = (y_predict_rf_train + y_predict_lgbm_train + y_predict_catboost_train + y_predict_xgboost_train) / 4

# --- 6. Evaluation ---
display_full_results("RandomForest", y_train, y_predict_rf_train, y_test, y_predict_rf_test)
display_full_results("LightGBM", y_train, y_predict_lgbm_train, y_test, y_predict_lgbm_test)
display_full_results("CatBoost", y_train, y_predict_catboost_train, y_test, y_predict_catboost_test)
display_full_results("XGBoost", y_train, y_predict_xgboost_train, y_test, y_predict_xgboost_test)
display_full_results("Ensembled Models", y_train, y_predict_train, y_test, y_predict_test)