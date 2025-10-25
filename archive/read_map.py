import osmnx as ox
import matplotlib.pyplot as plt
import gc
import os
from shapely.geometry import Point, LineString, Polygon, MultiPolygon


def main():
    # Create an output directory for the images
    output_dir = "map_plots"
    os.makedirs(output_dir, exist_ok=True)
    
    # List of tags to plot one by one. I've selected a few interesting ones.
    tags_to_plot = [
        "amenity", 
        "highway", 
        "leisure", 
        "natural", 
        "building", 
        "tourism", 
        "historic"
    ]
    
    caugiay_x_range = 105.75, 105.80
    caugiay_y_range = 21.0, 21.05
    
    # ax.set_xlim(105.66, 105.96) Save for later
    # ax.set_ylim(20.9, 21.13)
    
    hanoi_x_range = 105.66, 105.96
    hanoi_y_range = 20.9, 21.13
    
    x_range, y_range = hanoi_x_range, hanoi_y_range
    
    bbox_polygon = Polygon([
        (x_range[0], y_range[0]),  # bottom-left
        (x_range[1], y_range[0]),  # bottom-right
        (x_range[1], y_range[1]),  # top-right
        (x_range[0], y_range[1]),  # top-left
        (x_range[0], y_range[0])   # close polygon
    ])
    
    # Path to your map data
    xml_path = "hanoi_map.xml"
    
    print(f"Loading graph from {xml_path} to determine map boundaries...")
    G_full = ox.graph_from_xml(xml_path)
    G = ox.truncate.truncate_graph_bbox(G_full, bbox = (x_range[0], y_range[0], x_range[1], y_range[1]))

    del G_full
    print("Graph loaded.")

    tags_dict = {tag: True for tag in tags_to_plot}
    all_features = ox.features_from_xml(xml_path, tags=tags_dict)
    print("Load features from xml")
    all_features_sub = all_features[all_features.geometry.within(bbox_polygon) | all_features.geometry.touches(bbox_polygon)]
    print("Filter outside bbox")
    del all_features
    
    for tag in tags_to_plot:
        print(f"--- Processing tag: '{tag}' ---")
        
        try:
            # 1. Get POIs for this tag from our pre-filtered DataFrame
            # This is fast and uses NO new memory
            if tag in all_features_sub.columns:
                pois = all_features_sub[all_features_sub[tag].notna()]
            else:
                pois = all_features_sub.iloc[0:0] 

            if pois.empty:
                print(f"No features found for tag '{tag}' in the bounding box. Skipping.")
                continue
                
            print(f"Found {len(pois)} features for '{tag}'.")

            # 2. Create the plot
            # *** CODE FIX: Use plt.subplots() not plt.figure() ***
            fig, ax = plt.subplots(figsize=(100, 100))
            
            ax.set_xlim(x_range)
            ax.set_ylim(y_range)
            
            # 3. Plot the truncated graph
            ox.plot_graph(G, ax=ax, show=False, close=False, bgcolor="#FFFFFF", edge_color="k")

            # 4. Plot the POIs on top
            pois.plot(ax=ax, color='red', markersize=5)
            
            ax.set_title(f"Map of '{tag}' features in Hanoi (BBox)")
            
            # 5. Save the plot
            output_path = os.path.join(output_dir, f"{tag}_map.png")
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"Saved plot to {output_path}")
            plt.close(fig) 

        except Exception as e:
            print(f"An error occurred while processing tag '{tag}': {e}")
        
        finally:
            # 6. Clean up
            if 'pois' in locals():
                del pois
            gc.collect()
            print("Cleaned up memory.\n")

    del G
    del all_features_sub
    gc.collect()
    print("--- All tags processed. ---")

main()