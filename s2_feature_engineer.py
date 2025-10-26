
from math import pi, sin, cos, sqrt, atan2
import pandas as pd
import numpy as np 
from haversine import haversine, Unit
from shapely import Polygon, MultiPolygon, Point
import os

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

# # distance formular
# 
# ## Haversine	
# ```
# const R = 6371e3; // metres
# const φ1 = lat1 * Math.PI/180; // φ, λ in radians # φ:lat - ngang, λ: lon - doc
# const φ2 = lat2 * Math.PI/180;
# const Δφ = (lat2-lat1) * Math.PI/180;
# const Δλ = (lon2-lon1) * Math.PI/180;
# 
# const a = Math.sin(Δφ/2) * Math.sin(Δφ/2) +
#           Math.cos(φ1) * Math.cos(φ2) *
#           Math.sin(Δλ/2) * Math.sin(Δλ/2);
# const c = 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1-a));
# 
# const d = R * c; // in metres
# ```
# 
# ## Equirectangular approximation
# ```
# const x = (λ2-λ1) * Math.cos((φ1+φ2)/2);
# const y = (φ2-φ1);
# const d = Math.sqrt(x*x + y*y) * R;
# ```

R = int(6371)
pi_over_180 = pi/180
def distance_from_2_points_haversine(lon1, lat1, lon2, lat2):
    sigma1, sigma2 = lat1 * pi_over_180, lat2 * pi_over_180
    delta_sigma, delta_lamda = (lat2-lat1) * pi_over_180, (lon2-lon1) * pi_over_180
    a = sin(delta_sigma/2)**2 + cos(sigma1) * cos(sigma2) * (sin(delta_lamda/2)**2)
    c = 2 * atan2(sqrt(a), sqrt(1-1))
    return R * c

def distance_from_2_point_equirectangular_approximation(lon1, lat1, lon2, lat2):
    lambda1, lambda2 = lon1 * pi_over_180, lon2 * pi_over_180
    sigma1, sigma2 = lat1 * pi_over_180, lat2 * pi_over_180
    x = (lambda2-lambda1) * cos((sigma1 + sigma2)/2)
    y = (sigma2-sigma1)
    return sqrt(x**2 + y**2) * R

def check_inside(lons, lats, polygon):
    if Point(lons, lats).within(polygon):
        return True
    return False

def area_and_ppm_to_float(df):
  df1 = df.copy()
  df1['area'] = df['area'].str.replace('m²', '').astype(float)
  df1['price_per_m2'] = df['price_per_m2'].str.replace(' tr /m²', '').astype(float)
  return df1

def make_cols_type(df):
  df1 = df.copy()
  for col in ['project_name', 'posted_by', 'street', 'commune', 'ward', 'city']:
    df1[col] = df1[col].astype('category')

  return df1 

def lower_string(text):
    text = str(text)
    text = text.lower()
    return text

cwd = os.getcwd()
df = pd.read_csv(os.path.join(cwd, "data", "hanoi_listings_22432_dropPrice_augment_with_arcgis_nominatim.csv"), index_col=0)
print(df.shape)
print(df.columns)

# df["inside_bbox"] = np.vectorize(check_inside)(df['longitude'], df['latitude'], bbox_polygon)
# df = df[df["inside_bbox"] == True]
# df = df.drop(columns = ["inside_bbox"])
# print(df.shape)
df = df.drop(columns = ['link','listing_id', 'vip_status', 'posted_time_ago', 'image_url'])
# df.head()

df['title'] = np.vectorize(lower_string)(df['title'])
df['address'] = np.vectorize(lower_string)(df['address'])
df['description'] = np.vectorize(lower_string)(df['description'])
df['features'] = np.vectorize(lower_string)(df['features'])
df['project_name'] = np.vectorize(lower_string)(df['project_name'])
df['posted_by'] = np.vectorize(lower_string)(df['posted_by'])
# df.head()

df['street'] = None
df['commune'] = None
df['ward'] = None
df['city'] = None

for index, row in df.iterrows():
    address_components = [part.strip().lower() for part in row['address'].split(',')]
    for component in address_components:
        if "đường" in component:
            df.at[index, 'street'] = component
        elif "xã" in component:
            df.at[index, 'commune'] = component
        elif "phường" in component:
            df.at[index, 'ward'] = component 
        else:
            df.at[index, 'city'] = component

df = df.drop(columns = ['address'])

for index, row in df.iterrows():
    price_components = [part.strip().lower() for part in row['price'].split(' ')]
    if price_components[1] == "triệu":
        df.at[index, 'price_value_in_b'] = float(price_components[0]) * 0.001 
    else:
        df.at[index, 'price_value_in_b'] = float(price_components[0])

df = df.drop(columns = ['price'])

df = area_and_ppm_to_float(df)
df = make_cols_type(df)
df.head()

import unicodedata, re
def remove_vietnamese_accents_strip_whitespace(text):
    # Normalize NFD tách ký tự và dấu, sau đó loại bỏ dấu
    text = unicodedata.normalize('NFD', text)
    text = text.replace('đ', 'd').replace('Đ', 'D')
    text = text.encode('ascii', 'ignore').decode('utf-8')
    return ' '.join(text.split())
text = "🔥 vị trí tiềm năng – sinh lời cao – sổ đỏ sẵn sàng 🔥🏡 diện tích: 50m² – vuông vắn, phong thủy đẹp🚶‍♂️ cách 15m ra đường nhựa🧒 gần trường cấp 1-2-3, chợ, trạm y tế – bán kính chỉ 300m🌉 cách 4km tới cầu nhật tân, sân bay nội bài – kết nối trung tâm nhanh chóng💰 giá chỉ từ 2 tỷ – rẻ nhất khu vực💬 gọi ngay: e trưởng📞  để xem đất trực tiếp!"
print(remove_vietnamese_accents_strip_whitespace(text).strip())

feature_list = []

for index, item in df.iterrows():
    item_list = item['features'].split(",")
    for sub_item in item_list:
        sub_item = remove_vietnamese_accents_strip_whitespace(sub_item)
        sub_item = re.sub(r'^[^a-zA-Z0-9]+|[^a-zA-Z0-9]+$', '', sub_item)
        sub_item = re.sub(r'\s', '_', sub_item)
        if sub_item not in feature_list:
            df[sub_item] = False
            feature_list.append(sub_item)
        item[sub_item] = True

print(f"Total features extracted: {len(feature_list)}")
df = df.drop(columns = ['title', 'description', 'features'])      

df.head()

print(df.shape)

df = df[~df.price_value_in_b.isna()]
print(df.shape)

df = df[(df.area < 1000) & (df.price_per_m2 < 2000) & (df.price_value_in_b < 500)]

print(df.shape)

df = df.drop(df[(df.latitude < 20) | (df.latitude > 22) | (df.longitude < 105) | (df.longitude > 107)].index)

print(df.shape)

distances = []
for row in df.itertuples(index=False):
    distance = haversine(
        (row.arcgis_lat, row.arcgis_lon),
        (row.nominatim_lat, row.nominatim_lon),
        unit=Unit.KILOMETERS
    )
    distances.append(distance)

df['geocoder_discrepancy'] = distances
df['geocoder_discrepancy_log'] = np.log1p(df['geocoder_discrepancy'])

ward_centroids_blended = {}
ward_grouped = df.groupby('ward')

for ward_name, group in ward_grouped:
    all_lats = pd.concat([
        group['latitude'],
        group['arcgis_lat'],
        group['nominatim_lat']
    ], ignore_index=True)

    all_lons = pd.concat([
        group['longitude'],
        group['arcgis_lon'],
        group['nominatim_lon']
    ], ignore_index=True)

    ward_centroids_blended[ward_name] = {
        'lat': all_lats.mean(skipna=True),
        'lon': all_lons.mean(skipna=True)
    }

ward_centroid_distances = []
for row in df.itertuples(index=False):
    ward_name = row.ward
    centroid_coords = ward_centroids_blended.get(ward_name)
    
    distance = np.nan
    if centroid_coords:
        distance = haversine(
            (row.arcgis_lat, row.arcgis_lon),
            (centroid_coords['lat'], centroid_coords['lon']),
            unit=Unit.KILOMETERS
        )
    ward_centroid_distances.append(distance)

df['ward_centroid_distance'] = ward_centroid_distances
median_distance = df['ward_centroid_distance'].median()
df['ward_centroid_distance'].fillna(median_distance, inplace=True)
df['ward_centroid_distance_log'] = np.log1p(df['ward_centroid_distance'])
df[['street', 'commune', 'ward', 'city']] = df[['street', 'commune', 'ward', 'city']].replace(np.nan, "unknown")

df.info()

lat_in_range = df.latitude.between(20, 22, inclusive="neither")
lon_in_range = df.longitude.between(105, 107, inclusive="neither")

# Apply both masks
has_coordinate_df = df[lat_in_range & lon_in_range]
no_coordinate_df = df[~(lat_in_range & lon_in_range)]
print(has_coordinate_df.shape)
print(no_coordinate_df.shape)
print(df.shape)
del df


# ============================================================================
# PHASE 1 IMPROVEMENTS: Enhanced Feature Engineering
# Expected improvement: +0.5-1.0 km (2.39 → 1.5-2.0 km MAE)
# ============================================================================

# Hanoi city center (Hoan Kiem Lake)
CITY_CENTER_LAT = 21.0280
CITY_CENTER_LON = 105.8522

def add_city_center_distance(df, use_true_coords=True):
    """Add distance to Hanoi city center - captures centrality"""
    if use_true_coords and 'latitude' in df.columns:
        # For train data with true coordinates
        coords = df[['latitude', 'longitude']].values
        df['dist_to_center'] = [
            haversine((CITY_CENTER_LAT, CITY_CENTER_LON), (lat, lon), unit=Unit.KILOMETERS)
            if not (pd.isna(lat) or pd.isna(lon)) else np.nan
            for lat, lon in coords
        ]
    else:
        # Use geocoded average for test/unlabeled data
        df['geocoded_lat'] = (df['arcgis_lat'] + df['nominatim_lat']) / 2
        df['geocoded_lon'] = (df['arcgis_lon'] + df['nominatim_lon']) / 2
        coords = df[['geocoded_lat', 'geocoded_lon']].values
        df['dist_to_center'] = [
            haversine((CITY_CENTER_LAT, CITY_CENTER_LON), (lat, lon), unit=Unit.KILOMETERS)
            for lat, lon in coords
        ]
    
    # Binned distance for non-linear patterns
    df['dist_to_center_bin'] = pd.cut(
        df['dist_to_center'], 
        bins=[0, 5, 10, 15, 20, 100],
        labels=['0-5km', '5-10km', '10-15km', '15-20km', '20+km']
    )
    return df

def add_geocoder_features(df):
    """Geocoder ensemble - use both geocoders as features"""
    df['geocoded_lat_avg'] = (df['arcgis_lat'] + df['nominatim_lat']) / 2
    df['geocoded_lon_avg'] = (df['arcgis_lon'] + df['nominatim_lon']) / 2
    
    if 'geocoder_discrepancy' not in df.columns:
        df['geocoder_discrepancy'] = [
            haversine((row.arcgis_lat, row.arcgis_lon),
                     (row.nominatim_lat, row.nominatim_lon),
                     unit=Unit.KILOMETERS)
            for row in df.itertuples(index=False)
        ]
    
    df['geocoder_agreement'] = 1.0 / (1.0 + df['geocoder_discrepancy'])
    return df

def add_price_location_interactions(df):
    """Price patterns reveal location (expensive=central)"""
    df['total_value_indicator'] = df['price_per_m2'] * df['area']
    df['log_area'] = np.log1p(df['area'])
    df['log_price_per_m2'] = np.log1p(df['price_per_m2'])
    df['price_percentile'] = df['price_per_m2'].rank(pct=True)
    return df

def add_ward_target_encoding(df):
    """Ward encoding with NON-TARGET features only"""
    ward_stats = df.groupby('ward').agg({
        'price_per_m2': ['mean', 'std'],
        'area': ['mean', 'std']
    })
    ward_stats.columns = ['ward_mean_price', 'ward_std_price',
                          'ward_mean_area', 'ward_std_area']
    ward_stats.reset_index(inplace=True)
    
    ward_counts = df.groupby('ward').size().reset_index(name='ward_sample_count')
    ward_stats = ward_stats.merge(ward_counts, on='ward', how='left')
    
    df = df.merge(ward_stats, on='ward', how='left')
    
    df['ward_mean_price'].fillna(df['price_per_m2'].mean(), inplace=True)
    df['ward_std_price'].fillna(df['price_per_m2'].std(), inplace=True)
    df['ward_mean_area'].fillna(df['area'].mean(), inplace=True)
    df['ward_std_area'].fillna(df['area'].std(), inplace=True)
    df['ward_sample_count'].fillna(1, inplace=True)
    
    return df

# Apply enhanced features
print("Applying enhanced features...")
has_coordinate_df = add_city_center_distance(has_coordinate_df, use_true_coords=True)
has_coordinate_df = add_geocoder_features(has_coordinate_df)
has_coordinate_df = add_price_location_interactions(has_coordinate_df)
has_coordinate_df = add_ward_target_encoding(has_coordinate_df)
print("Enhanced features applied")

print(f"Feature engineering complete. Total columns: {len(has_coordinate_df.columns)}")

# Save datasets
has_coordinate_df.to_csv(os.path.join(cwd, "data", "has_coordinate_df.csv"))
no_coordinate_df.to_csv(os.path.join(cwd, "data", "no_coordinate_df.csv"))
print("Data saved")
