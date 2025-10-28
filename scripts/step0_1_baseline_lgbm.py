import pandas as pd
import numpy as np 
import lightgbm as lgb
from sklearn.multioutput import MultiOutputRegressor
from haversine import haversine, Unit
import os
from sklearn.utils import resample
from utils import *

def make_cols_type(df):
  df1 = df.copy()
  for col in ['project_name', 'posted_by', 'street', 'commune', 'ward', 'city']:
    df1[col] = df1[col].astype('category')

  return df1 

def score_the_prediction(y_true, y_predict):
  from haversine import haversine, Unit
  distances = [haversine(true, pred, unit=Unit.KILOMETERS) for true, pred in zip(y_true.to_numpy(), y_predict)]
  mae = np.mean(distances)
  rmse = np.sqrt(np.mean(np.square(distances)))
  print(f"Mean Absolute Error (MAE): {mae:.2f} km")
  print(f"Root Mean Squared Error (RMSE): {rmse:.2f} km")

cwd = os.getcwd()
data_dir = os.path.join(cwd, 'data')
has_coordinate_df = pd.read_csv(os.path.join(data_dir, 'has_coordinate_df_with_gdf_features.csv'), low_memory=False)
# no_coordinate_df = pd.read_csv(os.path.join(data_dir, 'no_coordinate_df_with_gdf_features.csv'))

df_test = has_coordinate_df.sample(500, random_state=42).copy()
df_train = has_coordinate_df[~has_coordinate_df.index.isin(df_test.index)]

features = [
    'area',
    'price_per_m2',
    'project_name',
    'posted_by',
    'arcgis_lat',
    'arcgis_lon',
    'nominatim_lat',
    'nominatim_lon',
    'geocoder_discrepancy_log',
    'ward_centroid_distance_log',
    'street',
    'commune',
    'ward',
    'city',
]

targets = [
    'latitude',
    'longitude'
]

X_train = df_train[features]
y_train = df_train[targets]

X_test = df_test[features]
y_true = df_test[targets]

# Convert categorical columns to category dtype for LightGBM
X_train = make_cols_type(X_train)
X_test = make_cols_type(X_test)

print("Training LightGBM model")
lgbm = lgb.LGBMRegressor(random_state=RANDOM_SEED, force_col_wise=True)

multi_output_model = MultiOutputRegressor(estimator=lgbm)

multi_output_model.fit(X_train, y_train)

y_test = multi_output_model.predict(X_test)
distances_test = [haversine(true, pred, unit=Unit.KILOMETERS) for true, pred in zip(y_true.to_numpy(), y_test)]
mae_test = np.mean(distances_test)
rmse_test = np.sqrt(np.mean(np.square(distances_test)))
median_test = np.median(distances_test)

y_predict_train = multi_output_model.predict(X_train)
distances_train = [haversine(true, pred, unit=Unit.KILOMETERS
                  ) for true, pred in zip(y_train.to_numpy(), y_predict_train)]
mae_train = np.mean(distances_train)
rmse_train = np.sqrt(np.mean(np.square(distances_train)))
median_train = np.median(distances_train)

print("Results:")
print(f"Train MAE: {mae_train:.2f} km | RMSE: {rmse_train:.2f} km | Median: {median_train:.2f} km")
print(f"Test MAE: {mae_test:.2f} km | RMSE: {rmse_test:.2f} km | Median: {median_test:.2f} km")
print(f"Overfitting: {mae_train - mae_test:+.2f} km ({((mae_train - mae_test)/mae_test * 100):+.1f}% gap)")
