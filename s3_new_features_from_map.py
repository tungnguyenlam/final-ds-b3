import os
import pandas as pd
import geopandas as gpd
from shapely.geometry import Polygon, Point, MultiPolygon
from tqdm.auto import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from utils_feature import tags_chosen, x_range, y_range, bbox_polygon

cwd = os.getcwd()
has_coordinate_df = pd.read_csv(os.path.join(cwd, "data", "has_coordinate_df.csv"), low_memory=False)
no_coordinate_df = pd.read_csv(os.path.join(cwd, "data", "no_coordinate_df.csv"), low_memory=False)

distance_range = [100, 200, 500, 1000]

def process_distance(args):
    """Process one distance for one tag"""
    df, coords_list, indices, tag, distance, gdf_path, coord_cols = args
    
    # Load gdf in worker
    gdf = gpd.read_parquet(gdf_path)
    
    results = []
    for idx, (lon, lat) in zip(indices, coords_list):
        point = Point(lon, lat)
        gs = gpd.GeoSeries([point], crs='EPSG:4326')
        gs_projected = gs.to_crs('EPSG:32648')
        circle_projected = gs_projected.buffer(distance)
        circle_xkm = circle_projected.to_crs('EPSG:4326').iloc[0]
        count = gdf.intersects(circle_xkm).sum()
        results.append((idx, count))
    
    return results, tag, distance


def process_tag_parallel(df, tag, coord_cols):
    """Process all distances for one tag in parallel"""
    # Load the gdf once per tag
    gdf_path = os.path.join(cwd, "features_from_hanoi_map", tag + ".parquet")
    
    # Prepare data
    indices = df.index.tolist()
    coords_list = list(zip(df[coord_cols[0]], df[coord_cols[1]]))
    
    # Process each distance in parallel
    num_workers = len(distance_range)  # One worker per distance!
    print(f"Processing tag '{tag}' with {num_workers} parallel workers (one per distance)")
    
    results_dict = {}
    
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        # Submit all distances in parallel
        futures = {}
        for distance in distance_range:
            future = executor.submit(
                process_distance,
                (df, coords_list, indices, tag, distance, gdf_path, coord_cols)
            )
            futures[future] = distance
        
        # Collect results
        for future in as_completed(futures):
            results, tag_result, distance = future.result()
            new_feature = "number_of_" + tag + "_in_" + str(distance) + "m"
            
            # Store results
            for idx, count in results:
                results_dict[(idx, new_feature)] = count
    
    # Update dataframe
    for (idx, feature_name), count in results_dict.items():
        df.loc[idx, feature_name] = count

def main():
    print("Processing has_coordinate_df")
    for tag in tqdm(tags_chosen, desc="Tags (has_coordinate)"):
        process_tag_parallel(
            has_coordinate_df,
            tag,
            coord_cols=['longitude', 'latitude']
        )

    print("Processing no_coordinate_df")
    for tag in tqdm(tags_chosen, desc="Tags (no_coordinate)"):
        process_tag_parallel(
            no_coordinate_df,
            tag,
            coord_cols=['arcgis_lon', 'arcgis_lat']
        )

    print("Saving results")
    has_coordinate_df.to_csv(os.path.join(cwd, "data", "has_coordinate_df_with_gdf_features.csv"), index=False)
    no_coordinate_df.to_csv(os.path.join(cwd, "data", "no_coordinate_df_with_gdf_features.csv"), index=False)

if __name__ == "__main__":
    main()