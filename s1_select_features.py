import osmnx as ox
import matplotlib.pyplot as plt
import gc
import os
from shapely.geometry import Point, LineString, Polygon, MultiPolygon

# Create an output directory for the images
cwd = os.getcwd()
output_dir = os.path.join(cwd, "features_from_hanoi_map")
os.makedirs(output_dir, exist_ok=True)
xml_path = os.path.join(cwd, "data", "hanoi_map.xml")

# List of tags to plot one by one. I've selected a few interesting ones.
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

# caugiay_x_range = 105.75, 105.80
# caugiay_y_range = 21.0, 21.05

hanoi_x_range = 105, 107
hanoi_y_range = 20, 22

x_range = hanoi_x_range
y_range = hanoi_y_range

bbox = Polygon([
    (x_range[0], y_range[0]),  # bottom-left
    (x_range[1], y_range[0]),  # bottom-right
    (x_range[1], y_range[1]),  # top-right
    (x_range[0], y_range[1]),  # top-left
    (x_range[0], y_range[0])   # close polygon
])

for tag in tags_chosen:
    pois = ox.features_from_xml(xml_path, tags={tag: True})
    print(pois.crs)
    pois = pois[pois.geometry.within(bbox) | pois.geometry.touches(bbox)]
    if pois.empty:
        print(f"No features found for tag '{tag}'. Skipping.")
        continue       
    print(f"Found {len(pois)} features for '{tag}'.")
    pois.to_parquet(os.path.join(output_dir, f"{tag}.parquet"))
    print("save complete")
    del pois
    gc.collect()