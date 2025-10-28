import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from sklearn.multioutput import MultiOutputRegressor
import os
from utils import display_full_results
from utils_prep import preprocess_for_catboost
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

categorical_cols = ['project_name', 'posted_by', 'street', 'commune', 'ward', 'city', 'dist_to_center_bin']
# Ensure only existing columns are included
categorical_cols = [col for col in categorical_cols if col in X_train_base.columns]
numerical_cols = [col for col in features if col not in categorical_cols]

# --- 3. Preprocessing for CatBoost ---
print("--- Preprocessing Data for CatBoost ---")
X_train_cat = preprocess_for_catboost(X_train_base, categorical_cols, numerical_cols)
X_test_cat = preprocess_for_catboost(X_test_base, categorical_cols, numerical_cols)
print(f"CatBoost features: {len(X_train_cat.columns)}")


# --- 4. Hyperparameter Tuning ---
# Note the 'estimator__' prefix to pass params to the CatBoostRegressor inside the wrapper
catboost_param_dist = {
    'estimator__learning_rate': uniform(0.01, 0.2),
    'estimator__iterations': randint(200, 2000),      # Their name for n_estimators
    'estimator__depth': randint(4, 10),               # Their name for max_depth
    'estimator__l2_leaf_reg': uniform(1, 10),         # Main regularization param
    'estimator__subsample': uniform(0.6, 0.4),        # Range is 0.6 to 1.0
    'estimator__rsm': uniform(0.6, 0.4)               # Their name for colsample_bytree (range 0.6 to 1.0)
}

# The base model to be tuned
# It's crucial to pass the list of categorical features here
catboost_model = CatBoostRegressor(
    random_seed=RANDOM_SEED, 
    verbose=0, # Keeps RandomizedSearchCV output clean
    cat_features=categorical_cols
)

# The estimator for RandomizedSearchCV is the MultiOutputRegressor
multi_output_model_to_tune = MultiOutputRegressor(estimator=catboost_model)

print("\nStarting hyperparameter search for CatBoost...")
random_search = RandomizedSearchCV(
    estimator=multi_output_model_to_tune,
    param_distributions=catboost_param_dist,
    n_iter=N_ITER,  # Budget of 10 random combinations
    cv=CV_FOLDS,
    scoring='neg_mean_absolute_error',
    n_jobs=N_JOBS_RANDSEARCH,
    verbose=1,
    random_state=RANDOM_SEED
)

random_search.fit(X_train_cat, y_train)

print(f"\nBest parameters found: {random_search.best_params_}")
best_score = random_search.best_score_
print(f"Best CV score (RMSE): {-best_score:.4f}")

# The best estimator is already a fitted MultiOutputRegressor
best_model = random_search.best_estimator_

# --- 5. Prediction ---
print("\nMaking predictions with the best model...")
y_predict_test = best_model.predict(X_test_cat)
y_predict_train = best_model.predict(X_train_cat)

# --- 6. Evaluation ---
print("\n--- CatBoost Tuned Results ---")
display_full_results("CatBoost Tuned", y_train, y_predict_train, y_test, y_predict_test)