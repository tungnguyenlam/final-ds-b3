import pandas as pd
import numpy as np 
import lightgbm as lgb
from haversine import haversine, Unit
import os
from sklearn.utils import resample

N_ITER = 10
N_JOBS_MODEL = -1
N_JOBS_RANDSEARCH = 2
CV_FOLDS = 4
RANDOM_SEED = 100

def calculate_metrics(y_true, y_predict):
    distances = [haversine(true, pred, unit=Unit.KILOMETERS) for true, pred in zip(y_true.to_numpy(), y_predict)]
    mae = np.mean(distances)
    rmse = np.sqrt(np.mean(np.square(distances)))
    median = np.median(distances)
    return mae, rmse, median

def display_results(model_name, y_true, y_predict):
    mae, rmse, median = calculate_metrics(y_true, y_predict)
    print(f"{model_name} - MAE: {mae:.2f} km | RMSE: {rmse:.2f} km | Median: {median:.2f} km")
    return mae, rmse, median

def display_overfitting(mae_train, mae_test):
    print(f"Overfitting: {mae_train - mae_test:+.2f} km ({((mae_train - mae_test)/mae_test * 100):+.1f}% gap)")

def display_full_results(model_name, y_true_train, y_predict_train, y_true_test, y_predict_test):
    print(f"\nResults for {model_name}:")
    mae_train, rmse_train, median_train = display_results(f"{model_name} Train", y_true_train, y_predict_train)
    mae_test, rmse_test, median_test = display_results(f"{model_name} Test", y_true_test, y_predict_test)
    display_overfitting(mae_train, mae_test)
    print("")

import pandas as pd
import re

def preprocess_for_rf_or_xgb(df, categorical_cols, numerical_cols, fit_columns=None):
    """
    Prepares data for RandomForest or XGBoost by performing median imputation and one-hot encoding.

    Args:
        df (pd.DataFrame): The input dataframe (e.g., X_train_base or X_test_base).
        categorical_cols (list): List of column names to be treated as categorical.
        numerical_cols (list): List of column names to be treated as numerical.
        fit_columns (list, optional): The list of columns from the fitted training data.
                                      If None, the function is in 'fit' mode.
                                      If provided, it's in 'transform' mode.

    Returns:
        if fit_columns is None:
            (pd.DataFrame, list): The processed dataframe and the list of its columns.
        else:
            pd.DataFrame: The processed dataframe aligned to fit_columns.
    """
    df_processed = df.copy()

    # Impute numerical columns with the median
    for col in numerical_cols:
        median_val = df_processed[col].median()
        df_processed[col] = df_processed[col].fillna(median_val)

    # Impute and one-hot encode categorical columns
    df_processed[categorical_cols] = df_processed[categorical_cols].fillna('unknown').astype(str)
    df_processed = pd.get_dummies(df_processed, columns=categorical_cols, dummy_na=False)

    if fit_columns:
        # Transform mode (for test set): align columns to the training set
        df_processed = df_processed.reindex(columns=fit_columns, fill_value=0)
        return df_processed
    else:
        # Fit mode (for training set): return processed df and its columns
        return df_processed, df_processed.columns.tolist()


def preprocess_for_lgbm(df, categorical_cols, numerical_cols):
    """
    Prepares data for LightGBM by performing median imputation, setting category dtypes,
    and sanitizing feature names.
    """
    df_processed = df.copy()

    # Impute numerical columns
    for col in numerical_cols:
        median_val = df_processed[col].median()
        df_processed[col] = df_processed[col].fillna(median_val)

    # Impute and convert categorical columns for LightGBM
    for col in categorical_cols:
        df_processed[col] = df_processed[col].fillna('unknown').astype('category')

    # Sanitize feature names
    df_processed.columns = [re.sub(r'[^A-Za-z0-9_]+', '_', col) for col in df_processed.columns]
    
    return df_processed


def preprocess_for_catboost(df, categorical_cols, numerical_cols):
    """
    Prepares data for CatBoost by performing median imputation and ensuring
    categorical features are strings.
    """
    df_processed = df.copy()
    
    # Impute numerical columns
    for col in numerical_cols:
        median_val = df_processed[col].median()
        df_processed[col] = df_processed[col].fillna(median_val)

    # Impute and convert categorical columns for CatBoost
    for col in categorical_cols:
        df_processed[col] = df_processed[col].fillna('unknown').astype(str)
        
    return df_processed

