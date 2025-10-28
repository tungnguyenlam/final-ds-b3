import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.multioutput import MultiOutputRegressor
import os
import re
from utils import *

# --- 1. Load Data ---
print("--- Running Step 0.4: Baseline XGBoost ---")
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

# --- 3. Preprocessing for XGBoost (One-Hot Encoding) ---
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
print("\nTraining XGBoost model...")
# Instantiate the XGBoost regressor
xgb_model = xgb.XGBRegressor(
    objective='reg:squarederror',
    random_state=RANDOM_SEED,
    n_jobs=N_JOBS_MODEL, # Use all available cores
    eval_metric='rmse'
)

# Wrap it with MultiOutputRegressor for multi-target regression
multi_output_xgb = MultiOutputRegressor(estimator=xgb_model)

multi_output_xgb.fit(X_train_xgb, y_train)
print("Training complete.")

# --- 5. Prediction ---
print("\nMaking predictions...")
y_predict_xgb_test = multi_output_xgb.predict(X_test_xgb)
y_predict_xgb_train = multi_output_xgb.predict(X_train_xgb)

# --- 6. Evaluation ---
print("\n--- XGBoost Baseline Results ---")
display_full_results("XGBoost", y_train, y_predict_xgb_train, y_test, y_predict_xgb_test)