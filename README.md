# UAV LiDAR Terrain Classification and Hazard Susceptibility Mapping

This repository contains a reproducible open-source workflow for high-resolution terrain classification and relative hazard susceptibility mapping using UAV LiDAR-derived geomorphometric variables and supervised machine-learning methods.

The workflow was developed for the FOSS4G 2026 Academic Track paper:

**Integrating Machine Learning with Open-Source GIS for Reproducible High-Resolution Terrain Classification and Hazard Mapping from UAV LiDAR Data**

## Overview

The aim of this repository is to provide a transparent, reusable, and reproducible geospatial workflow for deriving terrain susceptibility information from UAV LiDAR data using only open-source tools.

The workflow includes:

1. UAV LiDAR DEM loading and metadata inspection
2. NoData handling and raster preparation
3. Geomorphometric derivative extraction
4. Expert-based reference polygon rasterization
5. Machine-learning dataset preparation
6. Supervised classification using Random Forest, Support Vector Machine, and Gradient Boosting
7. Model validation using accuracy, precision, recall, F1-score, ROC-AUC, and confusion matrices
8. Feature-importance analysis
9. Spatial prediction of potentially unstable terrain
10. Probability raster generation
11. Percentile-based relative susceptibility classification
12. Automatic export of raster, table, and figure outputs

## Repository structure

```text
foss4g-2026-uav-lidar-terrain-ml/
│
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
│
├── data/
│   ├── raw/
│   │   └── DEM_Merge.tif
│   └── reference/
│       ├── training_polygons.shp
│       ├── training_polygons.shx
│       ├── training_polygons.dbf
│       ├── training_polygons.prj
│       └── training_polygons.cpg
│
├── notebooks/
│   └── 01_uav_lidar_terrain_ml_workflow.ipynb
│
├── scripts/
│   └── uav_lidar_terrain_ml_workflow.py
│
├── processed/
│   └── generated geomorphometric raster derivatives
│
└── outputs/
    ├── rasters/
    ├── tables/
    └── figures/
```

## Input data

The workflow requires two main inputs:

```text
data/raw/DEM_Merge.tif
data/reference/training_polygons.shp
```

The DEM is a UAV LiDAR-derived digital elevation model with a spatial resolution of 1 m.

The reference polygons contain two binary terrain classes:

```text
0 = stable terrain
1 = potentially unstable terrain
```

The coordinate reference system used in the case study is:

```text
EPSG:3765 / HTRS96 Croatia TM
```

## Main predictor variables

The following geomorphometric variables are derived from the DEM and used as machine-learning predictors:

| Predictor | Description |
|---|---|
| Elevation | Terrain elevation derived from the UAV LiDAR DEM |
| Slope | Terrain inclination in degrees |
| Aspect | Slope orientation in degrees |
| Roughness | Local elevation range calculated using a 3 × 3 moving window |
| TPI | Topographic Position Index calculated using a 5 × 5 moving window |
| Plan curvature | Horizontal curvature related to terrain convergence/divergence |
| Profile curvature | Downslope curvature related to slope-profile transitions |

A hillshade layer is also generated for visual interpretation, but it is not used as a machine-learning predictor.

## Machine-learning models

The workflow evaluates three supervised machine-learning models:

- Random Forest
- Support Vector Machine
- Gradient Boosting

Model performance is assessed using:

- Confusion matrix
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

The best-performing model is then applied to the full predictor stack to generate a probability raster representing the likelihood of potentially unstable terrain.

## Susceptibility classification

The final susceptibility map is derived from the model probability raster using percentile-based thresholds.

In the case study, the following percentiles were used:

| Class | Label | Probability range |
|---:|---|---|
| 0 | Very low | 0.0000–0.0867 |
| 1 | Low | >0.0867–0.6267 |
| 2 | Moderate | >0.6267–0.9233 |
| 3 | High | >0.9233–0.9933 |
| 4 | Very high | >0.9933–1.0000 |

This classification should be interpreted as a **relative susceptibility ranking** within the study area, not as an absolute landslide probability.

## Installation

It is recommended to create a separate Python environment before running the workflow.

Install the required packages with:

```bash
pip install -r requirements.txt
```

Required Python packages include:

```text
numpy
pandas
rasterio
geopandas
matplotlib
scipy
scikit-learn
shapely
fiona
pyproj
jupyter
```

## Running the workflow

Run the Jupyter Notebook:

```text
notebooks/01_uav_lidar_terrain_ml_workflow.ipynb
```

or execute the Python script:

```bash
python scripts/uav_lidar_terrain_ml_workflow.py
```

All outputs are automatically written to the following folders:

```text
processed/
outputs/rasters/
outputs/tables/
outputs/figures/
```

## Main outputs

The workflow automatically generates processed geomorphometric rasters, rasterized reference classes, model performance tables, feature-importance tables, ROC curves, confusion matrices, probability rasters, and final percentile-based susceptibility maps.

## Reproducibility

The workflow is designed to be reproducible from the input DEM and reference polygons. All intermediate and final outputs are generated automatically by the notebook or script.

```text
UAV LiDAR DEM
↓
Geomorphometric derivatives
↓
Reference polygon rasterization
↓
Machine-learning dataset
↓
Model training and validation
↓
Feature importance
↓
Probability raster
↓
Percentile-based susceptibility map
```

## Notes on interpretation

The output susceptibility map represents areas that are morphologically similar to expert-interpreted potentially unstable terrain. It should be interpreted as a relative screening product for terrain hazard assessment.

The map does not represent a complete field-validated landslide inventory. Further validation using field observations, engineering-geological data, and spatial cross-validation is recommended.

## Software

The workflow uses open-source software and libraries:

- Python
- Jupyter Notebook
- QGIS
- Rasterio
- GeoPandas
- NumPy
- pandas
- SciPy
- scikit-learn
- Matplotlib

## Citation

If you use this repository, please cite the associated FOSS4G 2026 Academic Track paper:

```text
Kranjčić, N., Bjelotomić Oršulić, O., Matijević, H., Vranić, S., 2026.
Integrating Machine Learning with Open-Source GIS for Reproducible High-Resolution Terrain Classification and Hazard Mapping from UAV LiDAR Data.
FOSS4G 2026 Academic Track.
```

A DOI or repository archive citation should be added after publication or Zenodo archiving.

## License

The source code is released under the MIT License.

The UAV LiDAR DEM and reference polygons are provided for reproducibility of the associated research case study. Please cite the associated paper and this repository when reusing the data or workflow.

## Contact

For questions about the workflow or associated research, please contact the corresponding author through the information provided in the associated paper.
