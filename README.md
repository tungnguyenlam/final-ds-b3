# Hanoi Real Estate Geolocation Prediction

Predicting precise latitude/longitude coordinates for Hanoi real estate listings using machine learning and graph neural networks.

## 📊 Project Overview

**Objective**: Predict accurate geographic coordinates (lat/lon) for real estate listings from textual descriptions, property features, and spatial data.

**Current Performance**:
- **Step 1 (Baseline CatBoost)**: 2.25 km MAE, 4.64 km RMSE
- **Step 2 (Enhanced Features)**: 1.79 km MAE, 3.35 km RMSE (+20.4%)
- **Step 3 (Ensemble)**: **1.74 km MAE**, **3.27 km RMSE** (+22.7%) ✅
- **GNN (PyTorch Geometric)**: ~16-20 km MAE (experimental)
- **Target Achieved**: <2.0 km MAE ✓

## 📁 Project Structure

```
final-ds/
├── scripts/                           # ✨ Step-by-step pipeline
│   ├── step1_baseline_catboost.py    # Baseline model (2.25 km MAE)
│   ├── step2_enhanced_features_catboost.py  # Enhanced (1.79 km MAE)
│   ├── step3_ensemble.py              # Ensemble (1.74 km MAE)
│   └── README.md                      # Scripts documentation
├── data/                              # Raw and processed datasets (ignored in git)
│   ├── hanoi_listings_*.csv          # Main dataset with coordinates
│   ├── arcgis.csv / nominatim.csv    # Geocoding results
│   └── hanoi_map.xml                 # OpenStreetMap data
├── features_from_hanoi_map/          # OSM spatial features (ignored in git)
│   ├── amenity.parquet
│   ├── highway.parquet
│   └── ... (7 feature types)
├── results/                           # Pipeline outputs (ignored in git)
│   ├── step1_baseline.txt
│   ├── step2_enhanced.txt
│   └── step3_ensemble.txt
├── archive/                           # Old exploratory notebooks
├── run_pipeline.py                    # ✨ Master pipeline script
├── s1_select_features.py             # Feature selection
├── s2_feature_engineer.ipynb         # Feature engineering notebook
├── s3_new_features_from_map.ipynb    # OSM proximity features
├── s4_graph_nn.ipynb                 # Graph Neural Network
├── STATUS.md                          # Current project status
├── NEXT_STEPS.md                      # Implementation guide
└── RESULTS.md                         # Detailed results analysis
```

## 🚀 Getting Started

### Prerequisites

```bash
# Create conda environment
conda create -n py12 python=3.12
conda activate py12

# Install dependencies
pip install pandas numpy scikit-learn
pip install lightgbm catboost xgboost
pip install torch torchvision torchaudio
pip install torch-geometric
pip install geopandas shapely pyproj
pip install haversine tqdm
```

### Running the Pipeline

**Run Complete Pipeline** (Recommended)
```bash
conda activate py12
python run_pipeline.py
# Runs all steps in sequence, outputs to results/
```

**Run Individual Steps**
```bash
conda activate py12
python scripts/step1_baseline_catboost.py   # Baseline: ~2.25 km MAE
python scripts/step2_enhanced_features_catboost.py  # Enhanced: ~1.79 km MAE
python scripts/step3_ensemble.py            # Ensemble: ~1.74 km MAE
```

**Run Notebooks** (for exploration)
```bash
jupyter notebook s2_feature_engineer.ipynb  # Feature engineering
jupyter notebook s4_graph_nn.ipynb          # GNN experiments
```

## 📈 Dataset

- **Labeled samples**: 2,179 listings with true lat/lon
- **Unlabeled samples**: 19,499 listings (only geocoded coordinates)
- **Features**: 107 total
  - Property: area, price_per_m2, ward, district
  - Boolean: 49 features from descriptions (balcony, parking, etc.)
  - Geocoded: arcgis_lat/lon, nominatim_lat/lon
  - OSM Spatial: Counts/distances to 7 POI types within 500m/1km/2km radii
  
**OSM Feature Types**: amenity, highway, leisure, natural, building, tourism, historic

## 🎯 Improvement Roadmap

### ✅ Phase 1: Quick Wins (Completed)
- [x] WeightedHaversineLoss for GNN
- [x] Enhanced metrics display
- [x] City center distance features
- [x] Ward target encoding
- [x] Geocoder ensemble features
- [x] Price-location interactions
- [x] Repository restructuring

### ✅ Phase 2: Ensemble Model (Completed)
- [x] 3 CatBoost variants with diverse hyperparameters
- [x] Optimized weight combination (40%/40%/20%)
- [x] Achieved 1.74 km MAE (22.7% improvement)

### 📅 Phase 3: Advanced Techniques (Optional)
- [ ] Fix GNN graph construction (spatial-only edges)
- [ ] Remove coordinate constraints
- [ ] Hierarchical prediction (ward → coordinates)
- [ ] Iterative pseudo-labeling on 19k samples
- [ ] Positional encoding for coordinates
- [ ] Curriculum learning
- [ ] Two-stage coarse-to-fine prediction

**Note**: Current 1.74 km MAE already exceeds targets. Phase 3 optional for research purposes.

See `NEXT_STEPS.md` for detailed implementation guidance.

## 🔬 Key Innovations

1. **Weighted Haversine Loss**: Prioritizes training on high-confidence samples
2. **Multi-Modal Graph**: Spatial + administrative + market similarity edges
3. **OSM Integration**: Rich spatial context from OpenStreetMap
4. **Geocoder Ensemble**: Combines ArcGIS + Nominatim predictions

## 📊 Model Architectures

### CatBoost Baseline
- MultiOutputRegressor with CatBoost
- 200 iterations, depth=8
- Native categorical feature handling
- 2.76 km MAE

### Graph Neural Network
- 3-layer GAT (Graph Attention Network)
- Hidden dims: 256 → 128 → 64
- Residual connections + LayerNorm
- Separate lat/lon prediction heads
- Adam optimizer with ReduceLROnPlateau

## 🛠️ Technical Details

### Coordinate System
- Input CRS: EPSG:4326 (WGS84, lat/lon)
- Buffer calculations: EPSG:32648 (UTM 48N, meters)
- Hanoi bounds: lat [20-22°N], lon [105-107°E]

### Evaluation Metrics
- **MAE**: Mean Absolute Error (km) - primary metric
- **RMSE**: Root Mean Squared Error (km)
- **Median Error**: Robust to outliers
- Distance calculated using Haversine formula

## 📝 Notes

- Data files are large and stored in Google Drive (not tracked by git)
- Best model checkpoints saved as `best_enhanced_gnn_model.pt`
- Training uses MPS (Apple Silicon GPU) when available, else CUDA/CPU

## 🙏 Acknowledgments

- OpenStreetMap for spatial data
- ArcGIS and Nominatim for geocoding services
- PyTorch Geometric for GNN framework

## 📧 Contact

For questions or collaboration, please open an issue in the repository.

---

**Last Updated**: 2025-10-25  
**Status**: ✅ **Phase 2 Complete** - Production Ready (1.74 km MAE achieved)

