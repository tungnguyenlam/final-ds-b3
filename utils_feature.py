from shapely.geometry import Polygon
from haversine import haversine, Unit

tags_chosen = [
    "amenity", 
    "highway", 
    "leisure", 
    "natural", 
    "building", 
    "tourism", 
    "historic",
    "public_transport",
    "shop",
    "healthcare",
    "education",
    "parking",
]

hanoi_x_range = 105, 107
hanoi_y_range = 20, 22

x_range = hanoi_x_range
y_range = hanoi_y_range

bbox_polygon = Polygon([
    (x_range[0], y_range[0]),
    (x_range[1], y_range[0]),
    (x_range[1], y_range[1]),
    (x_range[0], y_range[1]),
    (x_range[0], y_range[0])
])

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