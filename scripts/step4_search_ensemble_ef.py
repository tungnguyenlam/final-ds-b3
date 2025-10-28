import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.ensemble import RandomForestRegressor
import lightgbm as lgb
import xgboost as xgb
import os
import json
from utils import *
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint, uniform
import warnings
warnings.filterwarnings("ignore")

#  1. Load Data 
print(" Step 4: Tune and Ensemble All Models with Enhanced Features ")
cwd = os.getcwd()
data_dir = os.path.join(cwd, 'data')
has_coordinate_df = pd.read_csv(os.path.join(data_dir, 'has_coordinate_df_with_gdf_features.csv'))
has_coordinate_df = has_coordinate_df.drop(columns=['link', 'listing_id', 'vip_status', 'posted_time_ago', 'image_url', 'price_value_in_b'])

df_test = has_coordinate_df.sample(500, random_state=RANDOM_SEED).copy()
df_train = has_coordinate_df[~has_coordinate_df.index.isin(df_test.index)]

#  2. Define Features & Targets 
targets = ['latitude', 'longitude']
features = [col for col in has_coordinate_df.columns if col not in targets]

X_train_base = df_train[features].copy()
y_train = df_train[targets]
X_test_base = df_test[features].copy()
y_test = df_test[targets]

categorical_cols = ['project_name', 'posted_by', 'street', 'commune', 'ward', 'city', 'dist_to_center_bin']
categorical_cols = [col for col in categorical_cols if col in X_train_base.columns]
numerical_cols = [col for col in features if col not in categorical_cols]

#  3. Preprocessing 
print(" Preprocessing Data for All Models ")
X_train_rf, rf_cols = preprocess_for_rf_or_xgb(X_train_base, categorical_cols, numerical_cols)
X_test_rf = preprocess_for_rf_or_xgb(X_test_base, categorical_cols, numerical_cols, fit_columns=rf_cols)

X_train_lgbm = preprocess_for_lgbm(X_train_base, categorical_cols, numerical_cols)
X_test_lgbm = preprocess_for_lgbm(X_test_base, categorical_cols, numerical_cols)

X_train_cat = preprocess_for_catboost(X_train_base, categorical_cols, numerical_cols)
X_test_cat = preprocess_for_catboost(X_test_base, categorical_cols, numerical_cols)

X_train_xgb, xgb_cols = preprocess_for_rf_or_xgb(X_train_base, categorical_cols, numerical_cols)
X_test_xgb = preprocess_for_rf_or_xgb(X_test_base, categorical_cols, numerical_cols, fit_columns=xgb_cols)

#  4. Hyperparameter Tuning for All Models 

#  4.1 Define Parameter Grids 
lgbm_param_dist = {
    'estimator__n_estimators': randint(200, 1500), 'estimator__learning_rate': uniform(0.01, 0.15),
    'estimator__num_leaves': randint(20, 100), 'estimator__max_depth': randint(5, 40),
    'estimator__reg_alpha': uniform(0, 1), 'estimator__reg_lambda': uniform(0, 1),
    'estimator__colsample_bytree': uniform(0.6, 0.4)
}
rf_param_dist = {
    'estimator__n_estimators': randint(200, 1500), 'estimator__max_depth': randint(5, 40),
    'estimator__max_features': ['sqrt', 'log2', 0.5], 'estimator__min_samples_leaf': randint(1, 10),
    'estimator__min_samples_split': randint(2, 20)
}
catboost_param_dist = {
    'estimator__learning_rate': uniform(0.01, 0.15), 'estimator__iterations': randint(200, 1500),
    'estimator__depth': randint(4, 10), 'estimator__l2_leaf_reg': uniform(1, 10),
    'estimator__subsample': uniform(0.6, 0.4), 'estimator__rsm': uniform(0.6, 0.4)
}
xgb_param_dist = {
    'estimator__learning_rate': uniform(0.01, 0.15), 'estimator__n_estimators': randint(200, 1500),
    'estimator__max_depth': randint(3, 12), 'estimator__min_child_weight': randint(1, 10),
    'estimator__subsample': uniform(0.6, 0.4), 'estimator__colsample_bytree': uniform(0.6, 0.4),
    'estimator__gamma': uniform(0, 0.5)
}

models_to_tune = {
    "LGBM": (MultiOutputRegressor(lgb.LGBMRegressor(random_state=RANDOM_SEED, n_jobs=-1)), lgbm_param_dist, X_train_lgbm),
    "RF": (MultiOutputRegressor(RandomForestRegressor(random_state=RANDOM_SEED, n_jobs=-1)), rf_param_dist, X_train_rf),
    "CatBoost": (MultiOutputRegressor(CatBoostRegressor(random_seed=RANDOM_SEED, verbose=0, cat_features=categorical_cols)), catboost_param_dist, X_train_cat),
    "XGBoost": (MultiOutputRegressor(xgb.XGBRegressor(objective='reg:squarederror', random_state=RANDOM_SEED, n_jobs=-1, eval_metric='rmse')), xgb_param_dist, X_train_xgb)
}

best_estimators = {}
all_best_params = {}

for name, (model, params, X_train_data) in models_to_tune.items():
    print(f"\n--- Tuning {name} ---")
    search = RandomizedSearchCV(
        estimator=model, param_distributions=params, n_iter=N_ITER, cv=CV_FOLDS,
        scoring=OPTIMIZATION_METRIC, n_jobs=-1, verbose=1, random_state=42
    )
    search.fit(X_train_data, y_train)
    best_estimators[name] = search.best_estimator_
    
    # Store params for saving
    cleaned_params = {k.replace('estimator__', ''): v for k, v in search.best_params_.items()}
    all_best_params[name] = cleaned_params

    print(f"Best RMSE for {name}: {-search.best_score_:.4f}")
    print(f"Best params for {name}: {cleaned_params}")

#  5. Prediction with Tuned Models & Ensembling 
print(" Predicting with Tuned Models ")
predictions_train = {}
predictions_test = {}

data_map = {"LGBM": (X_train_lgbm, X_test_lgbm), "RF": (X_train_rf, X_test_rf), 
            "CatBoost": (X_train_cat, X_test_cat), "XGBoost": (X_train_xgb, X_test_xgb)}

for name, model in best_estimators.items():
    X_train_data, X_test_data = data_map[name]
    predictions_train[name] = model.predict(X_train_data)
    predictions_test[name] = model.predict(X_test_data)

# Simple Averaging Ensemble
y_predict_train = np.mean([preds for preds in predictions_train.values()], axis=0)
y_predict_test = np.mean([preds for preds in predictions_test.values()], axis=0)

#  6. Evaluation 
print(" Individual Tuned Model Results ")
for name in best_estimators.keys():
    display_full_results(f"{name} Tuned", y_train, predictions_train[name], y_test, predictions_test[name])

print(" Final Tuned Ensemble Results ")
display_full_results("Tuned Ensemble", y_train, y_predict_train, y_test, y_predict_test)

#  7. Save Best Parameters 
with open('results/step4_best_params.json', 'w') as f:
    json.dump(all_best_params, f, indent=4)
print("Best parameters saved to results/step4_best_params.json")