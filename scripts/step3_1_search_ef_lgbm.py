import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.multioutput import MultiOutputRegressor
from haversine import haversine, Unit
import os
import re
from utils import display_full_results
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint, uniform
from utils import *

# --- 1. Load Data ---
cwd = os.getcwd()
data_dir = os.path.join(cwd, 'data')
has_coordinate_df = pd.read_csv(os.path.join(data_dir, 'has_coordinate_df_with_gdf_features.csv'))
has_coordinate_df = has_coordinate_df.drop(columns = ['link', 'listing_id', 'vip_status', 'posted_time_ago', 'image_url', 'price_value_in_b'])

df_test = has_coordinate_df.sample(500, random_state=RANDOM_SEED).copy()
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

# --- 3. Preprocessing for LightGBM ---
print("Processing data for LightGBM...")
X_train_lgbm = preprocess_for_lgbm(X_train_base, categorical_cols, numerical_cols)
X_test_lgbm = preprocess_for_lgbm(X_test_base, categorical_cols, numerical_cols)
print(f"LGBM features: {len(X_train_lgbm.columns)}")

# --- 4. Hyperparameter Tuning ---
# Note the 'estimator__' prefix for each parameter
lgbm_param_dist = {
    'estimator__n_estimators': randint(100, 1000),
    'estimator__learning_rate': uniform(0.01, 0.2),
    'estimator__num_leaves': randint(20, 100),
    'estimator__max_depth': randint(5, 50),
    'estimator__reg_alpha': uniform(0, 1),
    'estimator__reg_lambda': uniform(0, 1),
    'estimator__colsample_bytree': uniform(0.6, 0.4) # Range from 0.6 to 1.0
}

# The base model to be tuned
lgbm_model = lgb.LGBMRegressor(random_state=RANDOM_SEED, n_jobs=N_JOBS_MODEL, verbose = 0) # n_jobs=1 inside wrapper to avoid over-subscription

# The estimator for RandomizedSearchCV is the MultiOutputRegressor
multi_output_model_to_tune = MultiOutputRegressor(estimator=lgbm_model)

print("\nStarting hyperparameter search...")
random_search = RandomizedSearchCV(
    estimator=multi_output_model_to_tune, # We tune the wrapper directly
    param_distributions=lgbm_param_dist,
    n_iter=N_ITER,
    cv=CV_FOLDS,
    scoring='neg_mean_absolute_error',
    n_jobs=N_JOBS_RANDSEARCH, # Parallelize the CV folds
    verbose=1,
    random_state=RANDOM_SEED
)

random_search.fit(X_train_lgbm, y_train)

print(f"\nBest parameters found: {random_search.best_params_}")
best_score = random_search.best_score_
print(f"Best CV score (RMSE): {-best_score:.4f}")

# The best estimator is already a fitted MultiOutputRegressor
best_model = random_search.best_estimator_

# --- 5. Prediction ---
print("\nMaking predictions with the best model...")
y_predict_test = best_model.predict(X_test_lgbm)
y_predict_train = best_model.predict(X_train_lgbm)

# --- 6. Evaluation ---
print("\n--- LightGBM Tuned Results ---")
display_full_results("LightGBM Tuned", y_train, y_predict_train, y_test, y_predict_test)