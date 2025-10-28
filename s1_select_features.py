import osmnx as ox
import matplotlib.pyplot as plt
import gc
import os
from shapely.geometry import Point, LineString, Polygon, MultiPolygon
from utils_feature import tags_chosen, bbox_polygon, x_range, y_range

# Create an output directory for the images
cwd = os.getcwd()
output_dir = os.path.join(cwd, "features_from_hanoi_map")
os.makedirs(output_dir, exist_ok=True)
xml_path = os.path.join(cwd, "data", "hanoi_map.xml")

for tag in tags_chosen:
    pois = ox.features_from_xml(xml_path, tags={tag: True})
    print(pois.crs)
    pois = pois[pois.geometry.within(bbox_polygon) | pois.geometry.touches(bbox_polygon)]
    if pois.empty:
        print(f"No features found for tag '{tag}'. Skipping.")
        continue       
    print(f"Found {len(pois)} features for '{tag}'.")
    pois.to_parquet(os.path.join(output_dir, f"{tag}.parquet"))
    print("save complete")
    del pois
    gc.collect()