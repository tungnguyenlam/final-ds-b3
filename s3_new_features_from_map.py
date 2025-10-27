
import os
import pandas as pd
import geopandas as gpd
from shapely.geometry import Polygon, Point, MultiPolygon
from tqdm.auto import tqdm
cwd = os.getcwd()
has_coordinate_df = pd.read_csv(os.path.join(cwd, "data", "has_coordinate_df.csv"))
no_coordinate_df = pd.read_csv(os.path.join(cwd, "data", "no_coordinate_df.csv"))

from s1_select_features import tags_chosen

distance_range = [200, 500, 1000]

hanoi_x_range = 105, 107
hanoi_y_range = 20, 22

x_range = hanoi_x_range
y_range = hanoi_y_range

bbox_polygon = Polygon([
    (x_range[0], y_range[0]),  # bottom-left
    (x_range[1], y_range[0]),  # bottom-right
    (x_range[1], y_range[1]),  # top-right
    (x_range[0], y_range[1]),  # top-left
    (x_range[0], y_range[0])   # close polygon
])

tags_chosen_df_dict = {}
gdf = gpd.read_parquet(os.path.join(cwd, "features_from_hanoi_map", "amenity.parquet"))


for tag in tqdm(tags_chosen, desc=f"Processing tags"):
    gdf = gpd.read_parquet(os.path.join(cwd, "features_from_hanoi_map", tag + ".parquet"))
    for distance in tqdm(distance_range, desc=f"Processing distances"):
        new_feature = tag + "_" + str(distance)
        pbar = tqdm(has_coordinate_df.iterrows(), total=len(has_coordinate_df))
        for i, row in pbar:
            lon = row['longitude']
            lat = row['latitude']
            point = Point(lon, lat)
            gs = gpd.GeoSeries([point], crs='EPSG:4326')
            gs_projected = gs.to_crs('EPSG:32648')
            circle_projected = gs_projected.buffer(distance) 
            circle_xkm = circle_projected.to_crs('EPSG:4326').iloc[0]
            count = gdf.intersects(circle_xkm).sum()
            has_coordinate_df.loc[i, new_feature] = count

for tag in tqdm(tags_chosen, desc=f"Processing tags"):
    gdf = gpd.read_parquet(os.path.join(cwd, "features_from_hanoi_map", tag + ".parquet"))
    for distance in tqdm(distance_range, desc=f"Processing distances"):
        new_feature = tag + "_" + str(distance)
        pbar = tqdm(no_coordinate_df.iterrows(), total=len(no_coordinate_df))
        for i, row in pbar:
            lon = row['arcgis_lon']
            lat = row['arcgis_lat']
            point = Point(lon, lat)
            gs = gpd.GeoSeries([point], crs='EPSG:4326')
            gs_projected = gs.to_crs('EPSG:32648')  # UTM 48N
            circle_projected = gs_projected.buffer(distance)  # 1000 meters
            circle_xkm = circle_projected.to_crs('EPSG:4326').iloc[0]
            count = gdf.intersects(circle_xkm).sum()
            no_coordinate_df.loc[i, new_feature] = count

has_coordinate_df.to_csv(os.path.join(cwd, "data", "has_coordinate_df_with_gdf_features.csv"), index=False)
no_coordinate_df.to_csv(os.path.join(cwd, "data", "no_coordinate_df_with_gdf_features.csv"), index=False)







