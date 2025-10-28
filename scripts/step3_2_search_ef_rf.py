import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.ensemble import RandomForestRegressor
import lightgbm as lgb
from haversine import haversine, Unit
import os
import re
from utils import calculate_metrics, display_results, display_overfitting, display_full_results
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint, uniform
from utils import *


# --- 1. Load Data ---
cwd = os.getcwd()
data_dir = os.path.join(cwd, 'data')
has_coordinate_df = pd.read_csv(os.path.join(data_dir, 'has_coordinate_df_with_gdf_features.csv'))
has_coordinate_df = has_coordinate_df.drop(columns = ['link', 'listing_id', 'vip_status', 'posted_time_ago', 'image_url', 'price_value_in_b'])
print(has_coordinate_df.shape)
print(has_coordinate_df.columns.tolist())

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

# --- 3. Preprocessing for Each Model ---

# --- 3.1 For RandomForest (One-Hot Encoding) ---
print("Processing data for RandomForest...")
X_train_rf, rf_cols = preprocess_for_rf_or_xgb(X_train_base, categorical_cols, numerical_cols)
X_test_rf = preprocess_for_rf_or_xgb(X_test_base, categorical_cols, numerical_cols, fit_columns=rf_cols)

print(f"RF features: {len(X_train_rf.columns)}")

# --- 4. Hyperparameter Tuning ---
# Note the 'estimator__' prefix for each parameter
rf_param_dist = {
    'estimator__n_estimators': randint(100, 1000),
    'estimator__max_depth': randint(5, 50),
    'estimator__max_features': ['sqrt', 'log2', 0.5, 1.0],
    'estimator__min_samples_leaf': randint(1, 10),
    'estimator__min_samples_split': randint(2, 20)
}

# The base model to be tuned
rf_model = RandomForestRegressor(random_state=RANDOM_SEED, n_jobs=N_JOBS_MODEL) # n_jobs=1 inside to avoid over-subscription

# The estimator for RandomizedSearchCV is now the MultiOutputRegressor
multi_output_model_to_tune = MultiOutputRegressor(estimator=rf_model)

print("\nStarting hyperparameter search...")
random_search = RandomizedSearchCV(
    estimator=multi_output_model_to_tune, # We tune the wrapper
    param_distributions=rf_param_dist,
    n_iter=N_ITER,
    cv=CV_FOLDS,
    scoring='neg_mean_absolute_error', # Switched to RMSE as recommended
    n_jobs=N_JOBS_RANDSEARCH, # Parallelize the CV folds
    verbose=1,
    random_state=RANDOM_SEED
)

random_search.fit(X_train_rf, y_train)

print(f"\nBest parameters found: {random_search.best_params_}")
best_score = random_search.best_score_
print(f"Best CV score (RMSE): {-best_score:.4f}")

# The best estimator is already a fitted MultiOutputRegressor
best_model = random_search.best_estimator_

# --- 5. Prediction ---
print("\nMaking predictions with the best model...")
y_predict_rf_test = best_model.predict(X_test_rf)
y_predict_rf_train = best_model.predict(X_train_rf)

# --- 6. Evaluation ---
display_full_results("RandomForest - Tuned", y_train, y_predict_rf_train, y_test, y_predict_rf_test)