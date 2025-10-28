import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.ensemble import RandomForestRegressor
import lightgbm as lgb
from xgboost import XGBRegressor
import os
from utils import display_full_results
from utils import *

# --- 1. Load Data ---
cwd = os.getcwd()
data_dir = os.path.join(cwd, 'data')
has_coordinate_df = pd.read_csv(os.path.join(data_dir, 'has_coordinate_df_with_gdf_features.csv'))
has_coordinate_df = has_coordinate_df.drop(columns=['link', 'listing_id', 'vip_status', 'posted_time_ago', 'image_url', 'price_value_in_b'])

df_test = has_coordinate_df.sample(500, random_state=42).copy()
df_train = has_coordinate_df[~has_coordinate_df.index.isin(df_test.index)]

# --- 2. Define Features & Targets ---
targets = ['latitude', 'longitude']
features = [col for col in has_coordinate_df.columns if col not in targets]

X_train_base = df_train[features].copy()
y_train = df_train[targets]
X_test_base = df_test[features].copy()
y_test = df_test[targets]

categorical_cols = ['project_name', 'posted_by', 'street', 'commune', 'ward', 'city', 'dist_to_center_bin']
# Ensure only existing columns are included
categorical_cols = [col for col in categorical_cols if col in X_train_base.columns]
numerical_cols = [col for col in features if col not in categorical_cols]

# --- 3. Preprocessing using specialized functions ---
print("--- Preprocessing Data for Models ---")

# For RandomForest
X_train_rf, rf_cols = preprocess_for_rf_or_xgb(X_train_base, categorical_cols, numerical_cols)
X_test_rf = preprocess_for_rf_or_xgb(X_test_base, categorical_cols, numerical_cols, fit_columns=rf_cols)
print(f"RandomForest features: {len(rf_cols)}")

# For XGBoost
X_train_xgb, xgb_cols = preprocess_for_rf_or_xgb(X_train_base, categorical_cols, numerical_cols)
X_test_xgb = preprocess_for_rf_or_xgb(X_test_base, categorical_cols, numerical_cols, fit_columns=xgb_cols)
print(f"XGBoost features: {len(xgb_cols)}")

# For LightGBM
X_train_lgbm = preprocess_for_lgbm(X_train_base, categorical_cols, numerical_cols)
X_test_lgbm = preprocess_for_lgbm(X_test_base, categorical_cols, numerical_cols)
print(f"LightGBM features: {len(X_train_lgbm.columns)}")

# For CatBoost
X_train_cat = preprocess_for_catboost(X_train_base, categorical_cols, numerical_cols)
X_test_cat = preprocess_for_catboost(X_test_base, categorical_cols, numerical_cols)
print(f"CatBoost features: {len(X_train_cat.columns)}")


# --- 4. Model Training ---
print("\n--- Training All Models ---")
rf_model = RandomForestRegressor(random_state=RANDOM_SEED, n_jobs=N_JOBS_MODEL)
lgbm_model = lgb.LGBMRegressor(random_state=RANDOM_SEED, n_jobs=N_JOBS_MODEL, force_col_wise=True)
catboost_model = CatBoostRegressor(random_seed=RANDOM_SEED, verbose=0, cat_features=categorical_cols)
xgboost_model = XGBRegressor(random_state=RANDOM_SEED, n_jobs=N_JOBS_MODEL, eval_metric='mae')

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
print("\n--- Predicting and Ensembling ---")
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
print("\n--- Individual and Ensemble Model Results ---")
display_full_results("RandomForest - Enhanced Features", y_train, y_predict_rf_train, y_test, y_predict_rf_test)
display_full_results("LightGBM - Enhanced Features", y_train, y_predict_lgbm_train, y_test, y_predict_lgbm_test)
display_full_results("CatBoost - Enhanced Features", y_train, y_predict_catboost_train, y_test, y_predict_catboost_test)
display_full_results("XGBoost - Enhanced Features", y_train, y_predict_xgboost_train, y_test, y_predict_xgboost_test)
display_full_results("Ensembled Models - Enhanced Features", y_train, y_predict_train, y_test, y_predict_test)