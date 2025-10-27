#!/usr/bin/env python3
"""
Generate Map Visualizations for OSM Features
Plots different feature types (amenity, highway, leisure, etc.) on Hanoi map
"""

import osmnx as ox
import matplotlib.pyplot as plt
import gc
import os
from shapely.geometry import Polygon

print("="*70)
print("GENERATING MAP PLOTS FOR OSM FEATURES")
print("="*70)

# Create output directory
output_dir = "map_plots"
os.makedirs(output_dir, exist_ok=True)
print(f"\nOutput directory: {output_dir}/")

# Tags to plot
tags_to_plot = [
    "amenity", 
    "highway", 
    "leisure", 
    "natural", 
    "building", 
    "tourism", 
    "historic"
]

# Hanoi bounding box
hanoi_x_range = 105.66, 105.96
hanoi_y_range = 20.9, 21.13

x_range = hanoi_x_range
y_range = hanoi_y_range

bbox = Polygon([
    (x_range[0], y_range[0]),  # bottom-left
    (x_range[1], y_range[0]),  # bottom-right
    (x_range[1], y_range[1]),  # top-right
    (x_range[0], y_range[1]),  # top-left
    (x_range[0], y_range[0])   # close polygon
])

# Path to map data
xml_path = "data/hanoi_map.xml"

print(f"\nLoading graph from {xml_path}...")
G = ox.graph_from_xml(xml_path)
print("Graph loaded")

# Loop through each tag
for i, tag in enumerate(tags_to_plot, 1):
    print(f"\n[{i}/{len(tags_to_plot)}] Processing '{tag}'...")
    
    try:
        # Load features for current tag
        pois = ox.features_from_xml(xml_path, tags={tag: True})
        
        # Filter to bounding box
        pois = pois[pois.geometry.within(bbox) | pois.geometry.touches(bbox)]
        
        # Check if any features found
        if pois.empty:
            print(f"  No features found for '{tag}', skipping")
            continue
            
        print(f"  Found {len(pois):,} features")

        # Create figure
        fig, ax = plt.subplots(figsize=(12, 12))
        
        # Plot base map
        ox.plot_graph(G, ax=ax, show=False, close=False, 
                     bgcolor="#FFFFFF", edge_color="k", 
                     node_size=0, edge_linewidth=0.5)

        # Plot POIs
        pois.plot(ax=ax, color='red', markersize=5, alpha=0.6)
        
        # Set limits AFTER plotting to ensure they are applied
        ax.set_xlim(x_range)
        ax.set_ylim(y_range)
        
        # Enable axis
        ax.axis('on')
        ax.set_title(f"Map of '{tag}' features in Hanoi", fontsize=16)
        ax.set_xlabel('Longitude', fontsize=14)
        ax.set_ylabel('Latitude', fontsize=14)
        ax.tick_params(axis='both', which='major', labelsize=12)
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        
        # Save plot
        output_path = os.path.join(output_dir, f"{tag}_map.png")
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {output_path}")
        plt.close(fig)

    except Exception as e:
        print(f"  Error processing '{tag}': {e}")
        
    finally:
        # Clean up memory
        if 'pois' in locals():
            del pois
        gc.collect()

print("\n" + "="*70)
print("MAP PLOTS COMPLETE")
print("="*70)
print(f"\nAll plots saved to: {output_dir}/")

