#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
UAV LiDAR Terrain Classification and Hazard Susceptibility Mapping

Reproducible open-source workflow for UAV LiDAR-derived geomorphometric
terrain classification and relative hazard susceptibility mapping.

Expected input structure:
    data/raw/DEM_Merge.tif
    data/reference/training_polygons.shp

Run from repository root or any subfolder inside the repository:
    python scripts/uav_lidar_terrain_ml_workflow.py
"""


# # UAV LiDAR Terrain Classification and Hazard Susceptibility Mapping
#
# This notebook implements a reproducible open-source workflow for UAV LiDAR-derived geomorphometric terrain classification and relative hazard susceptibility mapping.
#
# Expected input structure:
#
# ```text
# data/raw/DEM_Merge.tif
# data/reference/training_polygons.shp
# data/reference/training_polygons.shx
# data/reference/training_polygons.dbf
# data/reference/training_polygons.prj
# ```
#
# The workflow automatically creates:
#
# ```text
# processed/
# outputs/rasters/
# outputs/tables/
# outputs/figures/
# ```


# ## 0. Install and import required packages

import sys
import subprocess
from pathlib import Path
import warnings

required_packages = [
    "numpy",
    "pandas",
    "rasterio",
    "matplotlib",
    "scipy",
    "sklearn",
    "geopandas",
    "shapely",
    "fiona",
    "pyproj"
]

package_install_names = {
    "sklearn": "scikit-learn"
}

missing_packages = []

for package in required_packages:
    try:
        __import__(package)
    except ImportError:
        missing_packages.append(package)

if missing_packages:
    print("Missing packages:", missing_packages)
    print("Installing missing packages...")
    for package in missing_packages:
        install_name = package_install_names.get(package, package)
        subprocess.check_call([sys.executable, "-m", "pip", "install", install_name])

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import rasterio
import geopandas as gpd
import matplotlib.pyplot as plt

from rasterio.features import rasterize
from scipy.ndimage import generic_filter, uniform_filter

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    roc_curve,
    auc
)

print("All required packages are available.")



# ## 1. User settings
#
# The notebook automatically detects the repository root folder by searching for:
#
# ```text
# data/raw/
# data/reference/
# ```
#
# Therefore, it can be launched either from the repository root folder or from the `notebooks/` folder. Change `DEM_PATH` or `TRAINING_POLYGONS_PATH` only if your input filenames or locations are different.

# ------------------------------------------------------------------
# Automatic repository-root detection
# ------------------------------------------------------------------
# The notebook can be launched either from the repository root folder
# or from the notebooks/ folder. This function searches upwards until
# it finds the expected data/raw and data/reference folders.

def find_project_root(start_path=None):
    if start_path is None:
        start_path = Path.cwd()
    else:
        start_path = Path(start_path)

    candidates = [start_path] + list(start_path.parents)

    for candidate in candidates:
        raw_folder = candidate / "data" / "raw"
        reference_folder = candidate / "data" / "reference"
        if raw_folder.exists() and reference_folder.exists():
            return candidate

    raise FileNotFoundError(
        "Could not automatically find the repository root. "
        "Expected folders: data/raw and data/reference. "
        "Please run the notebook from the repository root or adjust BASE_FOLDER manually."
    )


# Automatically detected project root
BASE_FOLDER = find_project_root()

# >>> CHANGE HERE ONLY IF YOUR INPUT FILES HAVE DIFFERENT NAMES OR LOCATIONS <<<
DEM_PATH = BASE_FOLDER / "data" / "raw" / "DEM_Merge.tif"
TRAINING_POLYGONS_PATH = BASE_FOLDER / "data" / "reference" / "training_polygons.shp"
# >>> CHANGE HERE ONLY IF NEEDED <<<

PROCESSED_FOLDER = BASE_FOLDER / "processed"
OUTPUTS_FOLDER = BASE_FOLDER / "outputs"
RASTERS_FOLDER = OUTPUTS_FOLDER / "rasters"
TABLES_FOLDER = OUTPUTS_FOLDER / "tables"
FIGURES_FOLDER = OUTPUTS_FOLDER / "figures"

for folder in [PROCESSED_FOLDER, OUTPUTS_FOLDER, RASTERS_FOLDER, TABLES_FOLDER, FIGURES_FOLDER]:
    folder.mkdir(parents=True, exist_ok=True)

if not DEM_PATH.exists():
    raise FileNotFoundError(f"DEM file not found: {DEM_PATH}")

if not TRAINING_POLYGONS_PATH.exists():
    raise FileNotFoundError(f"Training polygons shapefile not found: {TRAINING_POLYGONS_PATH}")

print("Detected project root:", BASE_FOLDER)
print("DEM path:", DEM_PATH)
print("Training polygons:", TRAINING_POLYGONS_PATH)
print("Processed folder:", PROCESSED_FOLDER)
print("Output rasters folder:", RASTERS_FOLDER)
print("Output tables folder:", TABLES_FOLDER)
print("Output figures folder:", FIGURES_FOLDER)



# ## 2. Helper functions

def read_raster(path):
    """Read single-band raster as float32 and convert NoData to NaN."""
    with rasterio.open(path) as src:
        arr = src.read(1).astype("float32")
        profile = src.profile.copy()
        nodata = src.nodata
        if nodata is not None:
            arr[arr == nodata] = np.nan
    return arr, profile


def save_float_raster(array, path, profile, nodata=-9999.0):
    """Save float32 raster with NoData."""
    profile_out = profile.copy()
    profile_out.update(dtype="float32", count=1, nodata=nodata, compress="lzw")
    out = array.astype("float32").copy()
    out[np.isnan(out)] = nodata
    with rasterio.open(path, "w", **profile_out) as dst:
        dst.write(out, 1)


def save_int_raster(array, path, profile, nodata=-9999):
    """Save int16 raster with NoData."""
    profile_out = profile.copy()
    profile_out.update(dtype="int16", count=1, nodata=nodata, compress="lzw")
    out = array.copy()
    out = np.where(np.isnan(out), nodata, out).astype("int16")
    with rasterio.open(path, "w", **profile_out) as dst:
        dst.write(out, 1)


def save_current_figure(path):
    """Save current matplotlib figure to file and display it."""
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.show()
    print("Saved figure:", path)


def print_stats(name, arr):
    """Print basic descriptive statistics for raster array."""
    print(f"\n{name} statistics")
    print("Minimum:", np.nanmin(arr))
    print("Maximum:", np.nanmax(arr))
    print("Mean:", np.nanmean(arr))
    print("Median:", np.nanmedian(arr))
    print("Standard deviation:", np.nanstd(arr))



# ## 3. Load DEM and training polygons

dem, dem_profile = read_raster(DEM_PATH)

with rasterio.open(DEM_PATH) as src:
    dem_crs = src.crs
    dem_res = src.res
    dem_bounds = src.bounds
    dem_shape = (src.height, src.width)
    dem_width = src.width
    dem_height = src.height
    dem_nodata = src.nodata
    dem_transform = src.transform

valid_dem_pixels = np.count_nonzero(~np.isnan(dem))
nodata_dem_pixels = np.count_nonzero(np.isnan(dem))

print("\nDEM metadata")
print("CRS:", dem_crs)
print("Resolution:", dem_res)
print("Width:", dem_width)
print("Height:", dem_height)
print("Shape:", dem_shape)
print("Bounds:", dem_bounds)
print("NoData:", dem_nodata)
print("Valid pixels:", valid_dem_pixels)
print("NoData pixels:", nodata_dem_pixels)

print_stats("Elevation", dem)

plt.figure(figsize=(9, 7))
plt.imshow(dem)
plt.colorbar(label="Elevation (m)")
plt.title("Digital Elevation Model")
plt.xlabel("Column")
plt.ylabel("Row")
save_current_figure(FIGURES_FOLDER / "figure_01_dem.png")

plt.figure(figsize=(8, 5))
plt.hist(dem[~np.isnan(dem)].ravel(), bins=50)
plt.xlabel("Elevation (m)")
plt.ylabel("Frequency")
plt.title("Elevation Distribution")
save_current_figure(FIGURES_FOLDER / "figure_02_elevation_histogram.png")

training_gdf = gpd.read_file(TRAINING_POLYGONS_PATH)

print("\nTraining polygon layer")
print("CRS:", training_gdf.crs)
print("Columns:", list(training_gdf.columns))
print("Number of polygons:", len(training_gdf))

if "class" not in training_gdf.columns:
    raise KeyError("The training polygon layer must contain a numeric 'class' field with values 0 and 1.")

training_gdf["class"] = training_gdf["class"].astype(int)

if training_gdf.crs != dem_crs:
    print("Training polygons CRS differs from DEM CRS. Reprojecting polygons to DEM CRS...")
    training_gdf = training_gdf.to_crs(dem_crs)

training_gdf["area_m2"] = training_gdf.geometry.area

polygon_summary = (
    training_gdf
    .groupby("class")
    .agg(
        polygon_count=("class", "size"),
        total_area_m2=("area_m2", "sum"),
        mean_area_m2=("area_m2", "mean")
    )
    .reset_index()
)

polygon_summary_path = TABLES_FOLDER / "training_polygon_summary.csv"
polygon_summary.to_csv(polygon_summary_path, index=False)

print("\nTraining polygon summary:")
print(polygon_summary)
print("Saved polygon summary:", polygon_summary_path)

plt.figure(figsize=(9, 7))
plt.imshow(dem)
training_gdf.boundary.plot(ax=plt.gca(), linewidth=1)
plt.title("Training polygons over DEM")
plt.xlabel("Column")
plt.ylabel("Row")
save_current_figure(FIGURES_FOLDER / "figure_03_training_polygons_over_dem.png")



# ## 4. Terrain derivative extraction

xres, yres = dem_res
dy, dx = np.gradient(dem, yres, xres)

# Slope
slope_rad = np.arctan(np.sqrt(dx**2 + dy**2))
slope = np.degrees(slope_rad).astype("float32")
slope[np.isnan(dem)] = np.nan
save_float_raster(slope, PROCESSED_FOLDER / "slope_degrees.tif", dem_profile)
print_stats("Slope", slope)

plt.figure(figsize=(9, 7))
plt.imshow(slope)
plt.colorbar(label="Slope (degrees)")
plt.title("Slope derived from UAV LiDAR DEM")
plt.xlabel("Column")
plt.ylabel("Row")
save_current_figure(FIGURES_FOLDER / "figure_04_slope.png")

plt.figure(figsize=(8, 5))
plt.hist(slope[~np.isnan(slope)].ravel(), bins=50)
plt.xlabel("Slope (degrees)")
plt.ylabel("Frequency")
plt.title("Slope Distribution")
save_current_figure(FIGURES_FOLDER / "figure_05_slope_histogram.png")

# Aspect
aspect = np.degrees(np.arctan2(-dx, dy))
aspect = np.where(aspect < 0, 90.0 - aspect, 360.0 - aspect + 90.0)
aspect = np.where(aspect >= 360.0, aspect - 360.0, aspect)
aspect[np.isnan(dem)] = np.nan
aspect = aspect.astype("float32")
save_float_raster(aspect, PROCESSED_FOLDER / "aspect_degrees.tif", dem_profile)
print_stats("Aspect", aspect)

plt.figure(figsize=(9, 7))
plt.imshow(aspect)
plt.colorbar(label="Aspect (degrees)")
plt.title("Aspect derived from UAV LiDAR DEM")
plt.xlabel("Column")
plt.ylabel("Row")
save_current_figure(FIGURES_FOLDER / "figure_06_aspect.png")

# Hillshade
azimuth = 315.0
altitude = 45.0
az_rad = np.radians(azimuth)
alt_rad = np.radians(altitude)
aspect_rad = np.radians(aspect)

hillshade = 255.0 * (
    (np.cos(alt_rad) * np.cos(slope_rad)) +
    (np.sin(alt_rad) * np.sin(slope_rad) * np.cos(az_rad - aspect_rad))
)
hillshade = np.clip(hillshade, 0, 255)
hillshade[np.isnan(dem)] = np.nan
hillshade = hillshade.astype("float32")
save_float_raster(hillshade, PROCESSED_FOLDER / "hillshade.tif", dem_profile)
print_stats("Hillshade", hillshade)

plt.figure(figsize=(9, 7))
plt.imshow(hillshade, cmap="gray")
plt.colorbar(label="Hillshade")
plt.title("Hillshade derived from UAV LiDAR DEM")
plt.xlabel("Column")
plt.ylabel("Row")
save_current_figure(FIGURES_FOLDER / "figure_07_hillshade.png")

# Roughness 3x3
def roughness_func(values):
    valid = values[~np.isnan(values)]
    if valid.size == 0:
        return np.nan
    return np.nanmax(valid) - np.nanmin(valid)

roughness = generic_filter(dem, function=roughness_func, size=3, mode="constant", cval=np.nan).astype("float32")
roughness[np.isnan(dem)] = np.nan
save_float_raster(roughness, PROCESSED_FOLDER / "roughness_3x3.tif", dem_profile)
print_stats("Roughness 3x3", roughness)

plt.figure(figsize=(9, 7))
plt.imshow(roughness)
plt.colorbar(label="Roughness (m)")
plt.title("Terrain Roughness 3x3")
plt.xlabel("Column")
plt.ylabel("Row")
save_current_figure(FIGURES_FOLDER / "figure_08_roughness.png")

plt.figure(figsize=(8, 5))
plt.hist(roughness[~np.isnan(roughness)].ravel(), bins=50)
plt.xlabel("Roughness (m)")
plt.ylabel("Frequency")
plt.title("Terrain Roughness Distribution")
save_current_figure(FIGURES_FOLDER / "figure_09_roughness_histogram.png")

# TPI 5x5
window_size = 5
dem_filled = np.where(np.isnan(dem), 0, dem)
valid_mask_dem = np.where(np.isnan(dem), 0, 1).astype("float32")
local_sum = uniform_filter(dem_filled, size=window_size, mode="constant", cval=0) * (window_size ** 2)
local_count = uniform_filter(valid_mask_dem, size=window_size, mode="constant", cval=0) * (window_size ** 2)
local_mean = np.full_like(dem, np.nan, dtype="float32")
valid_neighbourhood = local_count > 0
local_mean[valid_neighbourhood] = local_sum[valid_neighbourhood] / local_count[valid_neighbourhood]
tpi = dem - local_mean
tpi[np.isnan(dem)] = np.nan
tpi = tpi.astype("float32")
save_float_raster(tpi, PROCESSED_FOLDER / "tpi_5x5.tif", dem_profile)
print_stats("TPI 5x5", tpi)

plt.figure(figsize=(9, 7))
plt.imshow(tpi)
plt.colorbar(label="TPI (m)")
plt.title("Topographic Position Index 5x5")
plt.xlabel("Column")
plt.ylabel("Row")
save_current_figure(FIGURES_FOLDER / "figure_10_tpi.png")

plt.figure(figsize=(8, 5))
plt.hist(tpi[~np.isnan(tpi)].ravel(), bins=50)
plt.xlabel("TPI (m)")
plt.ylabel("Frequency")
plt.title("TPI Distribution")
save_current_figure(FIGURES_FOLDER / "figure_11_tpi_histogram.png")

# Plan and profile curvature
dyy, dyx = np.gradient(dy, yres, xres)
dxy, dxx = np.gradient(dx, yres, xres)
p = dx
q = dy
r = dxx
s = (dxy + dyx) / 2.0
t = dyy
p2_q2 = p**2 + q**2

plan_num = (q**2 * r) - (2 * p * q * s) + (p**2 * t)
plan_den = np.power(p2_q2, 1.5)
profile_num = (p**2 * r) + (2 * p * q * s) + (q**2 * t)
profile_den = p2_q2 * np.power(1 + p2_q2, 1.5)

plan_curvature = np.full_like(dem, np.nan, dtype="float32")
profile_curvature = np.full_like(dem, np.nan, dtype="float32")
valid_plan = (plan_den != 0) & (~np.isnan(plan_den)) & (~np.isnan(plan_num))
valid_profile = (profile_den != 0) & (~np.isnan(profile_den)) & (~np.isnan(profile_num))
plan_curvature[valid_plan] = plan_num[valid_plan] / plan_den[valid_plan]
profile_curvature[valid_profile] = profile_num[valid_profile] / profile_den[valid_profile]
plan_curvature[np.isnan(dem)] = np.nan
profile_curvature[np.isnan(dem)] = np.nan
plan_curvature[np.abs(plan_curvature) > 10] = np.nan
profile_curvature[np.abs(profile_curvature) > 10] = np.nan
plan_curvature = plan_curvature.astype("float32")
profile_curvature = profile_curvature.astype("float32")
save_float_raster(plan_curvature, PROCESSED_FOLDER / "plan_curvature.tif", dem_profile)
save_float_raster(profile_curvature, PROCESSED_FOLDER / "profile_curvature.tif", dem_profile)
print_stats("Plan curvature", plan_curvature)
print_stats("Profile curvature", profile_curvature)

plan_vmin, plan_vmax = np.nanpercentile(plan_curvature, [2, 98])
prof_vmin, prof_vmax = np.nanpercentile(profile_curvature, [2, 98])

plt.figure(figsize=(9, 7))
plt.imshow(plan_curvature, vmin=plan_vmin, vmax=plan_vmax)
plt.colorbar(label="Plan curvature")
plt.title("Plan Curvature")
plt.xlabel("Column")
plt.ylabel("Row")
save_current_figure(FIGURES_FOLDER / "figure_12_plan_curvature.png")

plt.figure(figsize=(9, 7))
plt.imshow(profile_curvature, vmin=prof_vmin, vmax=prof_vmax)
plt.colorbar(label="Profile curvature")
plt.title("Profile Curvature")
plt.xlabel("Column")
plt.ylabel("Row")
save_current_figure(FIGURES_FOLDER / "figure_13_profile_curvature.png")



# ## 5. Predictor stack and reference rasterization

predictors = {
    "elevation": dem,
    "slope": slope,
    "aspect": aspect,
    "roughness": roughness,
    "tpi": tpi,
    "plan_curvature": plan_curvature,
    "profile_curvature": profile_curvature,
}

feature_columns = list(predictors.keys())

valid_predictor_mask = np.ones(dem.shape, dtype=bool)
for arr in predictors.values():
    valid_predictor_mask &= ~np.isnan(arr)

common_valid_pixels = np.count_nonzero(valid_predictor_mask)
invalid_pixels = np.count_nonzero(~valid_predictor_mask)

print("\nPredictor stack summary")
print("Predictor variables:", feature_columns)
print("Common valid pixels:", common_valid_pixels)
print("Invalid pixels:", invalid_pixels)

features_df = pd.DataFrame({name: arr[valid_predictor_mask] for name, arr in predictors.items()})
features_csv_path = TABLES_FOLDER / "terrain_predictor_stack_valid_pixels.csv"
features_df.to_csv(features_csv_path, index=False)
print("Saved predictor stack table:", features_csv_path)
print("Feature table shape:", features_df.shape)

training_shapes = [
    (geom, int(value))
    for geom, value in zip(training_gdf.geometry, training_gdf["class"])
    if geom is not None and not geom.is_empty
]

reference_class = rasterize(
    training_shapes,
    out_shape=dem.shape,
    transform=dem_transform,
    fill=-9999,
    dtype="int16",
    all_touched=True
)

reference_class = reference_class.astype("int16")
reference_class_path = RASTERS_FOLDER / "reference_classes_from_training_polygons.tif"
save_int_raster(reference_class.astype("float32"), reference_class_path, dem_profile, nodata=-9999)
print("\nSaved rasterized reference classes:", reference_class_path)

reference_valid_mask = valid_predictor_mask & np.isin(reference_class, [0, 1])
reference_stable_pixels = np.sum(reference_class[reference_valid_mask] == 0)
reference_unstable_pixels = np.sum(reference_class[reference_valid_mask] == 1)
reference_total_pixels = reference_stable_pixels + reference_unstable_pixels

print("\nRasterized reference class statistics")
print("Stable pixels:", reference_stable_pixels)
print("Unstable pixels:", reference_unstable_pixels)
print("Total reference pixels:", reference_total_pixels)
print("Stable percentage:", round(reference_stable_pixels / reference_total_pixels * 100, 2), "%")
print("Unstable percentage:", round(reference_unstable_pixels / reference_total_pixels * 100, 2), "%")

reference_stats = pd.DataFrame([{
    "stable_pixels": int(reference_stable_pixels),
    "unstable_pixels": int(reference_unstable_pixels),
    "total_reference_pixels": int(reference_total_pixels),
    "stable_percentage": round(reference_stable_pixels / reference_total_pixels * 100, 2),
    "unstable_percentage": round(reference_unstable_pixels / reference_total_pixels * 100, 2)
}])

reference_stats_path = TABLES_FOLDER / "rasterized_reference_class_statistics.csv"
reference_stats.to_csv(reference_stats_path, index=False)
print("Saved reference class statistics:", reference_stats_path)

plot_reference = reference_class.astype("float32")
plot_reference[plot_reference == -9999] = np.nan

plt.figure(figsize=(9, 7))
plt.imshow(hillshade, cmap="gray")
plt.imshow(plot_reference, alpha=0.55, vmin=0, vmax=1)
plt.colorbar(label="Reference class: 0 = stable, 1 = unstable")
plt.title("Rasterized Training Polygons over Hillshade")
plt.xlabel("Column")
plt.ylabel("Row")
save_current_figure(FIGURES_FOLDER / "figure_14_reference_classes_over_hillshade.png")



# ## 6. Build machine-learning dataset

ml_data = {name: arr[reference_valid_mask] for name, arr in predictors.items()}
ml_data["class"] = reference_class[reference_valid_mask]

ml_df = pd.DataFrame(ml_data)
ml_df = ml_df[ml_df["class"].isin([0, 1])].copy()
ml_df["class"] = ml_df["class"].astype(int)

print("\nML dataset from real training polygons")
print("Columns:", list(ml_df.columns))
print("Shape:", ml_df.shape)
print("Class distribution:")
print(ml_df["class"].value_counts())
print("Class distribution (%):")
print((ml_df["class"].value_counts(normalize=True) * 100).round(2))

ml_csv_path = TABLES_FOLDER / "ml_training_dataset_real_polygons.csv"
ml_df.to_csv(ml_csv_path, index=False)
print("Saved ML dataset:", ml_csv_path)

if ml_df["class"].nunique() < 2:
    raise ValueError("ML dataset contains only one class. Check training polygons.")



# ## 7. Train and validate machine-learning models

sample_size = 100000

if len(ml_df) > sample_size:
    sample_fraction = sample_size / len(ml_df)
    ml_sample = (
        ml_df
        .groupby("class", group_keys=False)
        .apply(lambda x: x.sample(frac=sample_fraction, random_state=42))
        .reset_index(drop=True)
    )
else:
    ml_sample = ml_df.copy().reset_index(drop=True)

print("\nSampled ML dataset")
print("Columns:", list(ml_sample.columns))
print("Shape:", ml_sample.shape)
print("Class distribution:")
print(ml_sample["class"].value_counts())
print("Class distribution (%):")
print((ml_sample["class"].value_counts(normalize=True) * 100).round(2))

X = ml_sample[feature_columns]
y = ml_sample["class"].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

print("\nTraining samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    ),
    "Support Vector Machine": Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=42))
    ]),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )
}

results = []
trained_models = {}
prediction_store = {}

for model_name, model in models.items():
    print("\n" + "=" * 60)
    print("Training model:", model_name)
    model.fit(X_train, y_train)
    trained_models[model_name] = model
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_prob) if y_prob is not None else np.nan
    cm = confusion_matrix(y_test, y_pred)
    results.append({
        "Model": model_name,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1-score": f1,
        "ROC-AUC": roc_auc
    })
    prediction_store[model_name] = {"y_pred": y_pred, "y_prob": y_prob, "confusion_matrix": cm}
    print("Confusion matrix:")
    print(cm)
    print(classification_report(y_test, y_pred, digits=4))

results_df = pd.DataFrame(results).sort_values(by="F1-score", ascending=False)
performance_path = TABLES_FOLDER / "model_performance_comparison_real_polygons.csv"
results_df.to_csv(performance_path, index=False)

print("\nModel performance summary:")
print(results_df)
print("Saved model performance table:", performance_path)



# ## 8. Accuracy figures and ROC curves

for model_name, values in prediction_store.items():
    cm = values["confusion_matrix"]
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Stable", "Potentially unstable"]
    )
    disp.plot(ax=ax, values_format="d", colorbar=True)
    ax.set_title(f"Confusion Matrix - {model_name}")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Reference class")
    safe_name = model_name.lower().replace(" ", "_").replace("-", "_")
    fig_path = FIGURES_FOLDER / f"confusion_matrix_real_polygons_{safe_name}.png"
    plt.tight_layout()
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.show()
    print("Saved confusion matrix:", fig_path)

plt.figure(figsize=(7, 6))
for model_name, values in prediction_store.items():
    y_prob = values["y_prob"]
    if y_prob is None:
        continue
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    model_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"{model_name} (AUC = {model_auc:.3f})")

plt.plot([0, 1], [0, 1], linestyle="--", label="Random classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves for Machine Learning Models")
plt.legend(loc="lower right")
plt.grid(True)
roc_path = FIGURES_FOLDER / "roc_curves_all_models_real_polygons.png"
plt.tight_layout()
plt.savefig(roc_path, dpi=300, bbox_inches="tight")
plt.show()
print("Saved ROC curve figure:", roc_path)

metrics_to_plot = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
performance_plot_df = results_df.set_index("Model")[metrics_to_plot]
ax = performance_plot_df.plot(kind="bar", figsize=(10, 6))
ax.set_ylim(0, 1.05)
ax.set_ylabel("Metric value")
ax.set_xlabel("Model")
ax.set_title("Model Performance Comparison")
ax.legend(loc="lower right")
plt.xticks(rotation=20, ha="right")
plt.grid(axis="y")
performance_fig_path = FIGURES_FOLDER / "model_performance_comparison_real_polygons.png"
plt.tight_layout()
plt.savefig(performance_fig_path, dpi=300, bbox_inches="tight")
plt.show()
print("Saved performance comparison figure:", performance_fig_path)



# ## 9. Feature importance

feature_importance_tables = {}

for model_name in ["Random Forest", "Gradient Boosting"]:
    model = trained_models[model_name]
    if not hasattr(model, "feature_importances_"):
        continue
    importance_df = pd.DataFrame({
        "feature": feature_columns,
        "importance": model.feature_importances_
    }).sort_values(by="importance", ascending=False)
    feature_importance_tables[model_name] = importance_df
    safe_name = model_name.lower().replace(" ", "_")
    csv_path = TABLES_FOLDER / f"real_polygons_{safe_name}_feature_importance.csv"
    importance_df.to_csv(csv_path, index=False)
    print(f"\n{model_name} feature importance:")
    print(importance_df)
    print("Saved feature importance table:", csv_path)

    plt.figure(figsize=(8, 5))
    plt.bar(importance_df["feature"], importance_df["importance"])
    plt.ylabel("Importance")
    plt.xlabel("Predictor variable")
    plt.title(f"{model_name} Feature Importance")
    plt.xticks(rotation=45, ha="right")
    fig_path = FIGURES_FOLDER / f"feature_importance_real_polygons_{safe_name}.png"
    plt.tight_layout()
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.show()
    print("Saved feature importance figure:", fig_path)



# ## 10. Spatial prediction and susceptibility mapping

best_model_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_model_name]
print("\nBest model based on F1-score:", best_model_name)

X_all = pd.DataFrame({name: predictors[name][valid_predictor_mask] for name in feature_columns})
print("Spatial prediction dataset shape:", X_all.shape)

probability_raster = np.full(dem.shape, np.nan, dtype="float32")
probability_values = best_model.predict_proba(X_all)[:, 1] if hasattr(best_model, "predict_proba") else best_model.predict(X_all).astype("float32")
probability_raster[valid_predictor_mask] = probability_values.astype("float32")

probability_path = RASTERS_FOLDER / "hazard_susceptibility_probability_real_polygons_best_model.tif"
save_float_raster(probability_raster, probability_path, dem_profile)
print("Saved probability raster:", probability_path)

plt.figure(figsize=(9, 7))
plt.imshow(probability_raster, vmin=0, vmax=1)
plt.colorbar(label="Probability of potentially unstable terrain")
plt.title(f"Hazard Susceptibility Probability - {best_model_name}")
plt.xlabel("Column")
plt.ylabel("Row")
probability_fig_path = FIGURES_FOLDER / "hazard_susceptibility_probability_real_polygons_best_model.png"
plt.tight_layout()
plt.savefig(probability_fig_path, dpi=300, bbox_inches="tight")
plt.show()
print("Saved probability figure:", probability_fig_path)

# Fixed-threshold susceptibility classes
susceptibility_class = np.full(dem.shape, np.nan, dtype="float32")
susceptibility_class[(probability_raster >= 0.0) & (probability_raster < 0.2)] = 0
susceptibility_class[(probability_raster >= 0.2) & (probability_raster < 0.4)] = 1
susceptibility_class[(probability_raster >= 0.4) & (probability_raster < 0.6)] = 2
susceptibility_class[(probability_raster >= 0.6) & (probability_raster < 0.8)] = 3
susceptibility_class[(probability_raster >= 0.8) & (probability_raster <= 1.0)] = 4
susceptibility_class[np.isnan(probability_raster)] = np.nan

susceptibility_class_path = RASTERS_FOLDER / "hazard_susceptibility_classes_real_polygons_best_model_fixed_thresholds.tif"
save_int_raster(susceptibility_class, susceptibility_class_path, dem_profile, nodata=-9999)
print("Saved fixed-threshold susceptibility class raster:", susceptibility_class_path)

# Percentile-based susceptibility classes
valid_prob = probability_raster[~np.isnan(probability_raster)]
p20, p40, p60, p80 = np.nanpercentile(valid_prob, [20, 40, 60, 80])
print("\nPercentile thresholds")
print("20th percentile:", p20)
print("40th percentile:", p40)
print("60th percentile:", p60)
print("80th percentile:", p80)

susceptibility_percentile = np.full(dem.shape, np.nan, dtype="float32")
susceptibility_percentile[(probability_raster >= 0.0) & (probability_raster <= p20)] = 0
susceptibility_percentile[(probability_raster > p20) & (probability_raster <= p40)] = 1
susceptibility_percentile[(probability_raster > p40) & (probability_raster <= p60)] = 2
susceptibility_percentile[(probability_raster > p60) & (probability_raster <= p80)] = 3
susceptibility_percentile[(probability_raster > p80)] = 4
susceptibility_percentile[np.isnan(probability_raster)] = np.nan

susceptibility_percentile_path = RASTERS_FOLDER / "hazard_susceptibility_classes_percentile.tif"
save_int_raster(susceptibility_percentile, susceptibility_percentile_path, dem_profile, nodata=-9999)
print("Saved percentile-based susceptibility class raster:", susceptibility_percentile_path)

plt.figure(figsize=(9, 7))
plt.imshow(susceptibility_percentile, vmin=0, vmax=4)
cbar = plt.colorbar(label="Susceptibility class")
cbar.set_ticks([0, 1, 2, 3, 4])
cbar.set_ticklabels(["Very low", "Low", "Moderate", "High", "Very high"])
plt.title(f"Percentile-based Hazard Susceptibility Classes - {best_model_name}")
plt.xlabel("Column")
plt.ylabel("Row")
susceptibility_percentile_fig_path = FIGURES_FOLDER / "hazard_susceptibility_classes_percentile.png"
plt.tight_layout()
plt.savefig(susceptibility_percentile_fig_path, dpi=300, bbox_inches="tight")
plt.show()
print("Saved percentile susceptibility figure:", susceptibility_percentile_fig_path)

class_labels = {0: "Very low", 1: "Low", 2: "Moderate", 3: "High", 4: "Very high"}
valid_susc = susceptibility_percentile[~np.isnan(susceptibility_percentile)].astype("int16")
class_values, class_counts = np.unique(valid_susc, return_counts=True)
total_susceptibility_pixels = class_counts.sum()
class_stats = pd.DataFrame({
    "class": class_values,
    "label": [class_labels[int(v)] for v in class_values],
    "pixels": class_counts,
    "percentage": np.round(class_counts / total_susceptibility_pixels * 100, 2)
})
class_stats_path = TABLES_FOLDER / "hazard_susceptibility_class_statistics_percentile.csv"
class_stats.to_csv(class_stats_path, index=False)
print("\nPercentile susceptibility class statistics:")
print(class_stats)
print("Saved percentile susceptibility class statistics:", class_stats_path)

percentile_thresholds = pd.DataFrame([{
    "p20": p20,
    "p40": p40,
    "p60": p60,
    "p80": p80
}])
percentile_thresholds_path = TABLES_FOLDER / "probability_percentile_thresholds.csv"
percentile_thresholds.to_csv(percentile_thresholds_path, index=False)
print("Saved percentile thresholds:", percentile_thresholds_path)



# ## 11. Summary tables

derivative_stats_records = []
all_derivatives = {
    "elevation": dem,
    "slope": slope,
    "aspect": aspect,
    "roughness_3x3": roughness,
    "tpi_5x5": tpi,
    "plan_curvature": plan_curvature,
    "profile_curvature": profile_curvature,
    "hillshade": hillshade
}

for name, arr in all_derivatives.items():
    derivative_stats_records.append({
        "variable": name,
        "minimum": np.nanmin(arr),
        "maximum": np.nanmax(arr),
        "mean": np.nanmean(arr),
        "median": np.nanmedian(arr),
        "std_dev": np.nanstd(arr),
        "valid_pixels": np.count_nonzero(~np.isnan(arr))
    })

derivative_stats_df = pd.DataFrame(derivative_stats_records)
derivative_stats_path = TABLES_FOLDER / "terrain_derivative_statistics.csv"
derivative_stats_df.to_csv(derivative_stats_path, index=False)
print("\nTerrain derivative statistics:")
print(derivative_stats_df)
print("Saved derivative statistics:", derivative_stats_path)

summary = {
    "DEM_file": str(DEM_PATH),
    "training_polygons": str(TRAINING_POLYGONS_PATH),
    "DEM_CRS": str(dem_crs),
    "DEM_resolution_x": dem_res[0],
    "DEM_resolution_y": dem_res[1],
    "DEM_rows": dem_shape[0],
    "DEM_columns": dem_shape[1],
    "DEM_valid_pixels": int(valid_dem_pixels),
    "DEM_nodata_pixels": int(nodata_dem_pixels),
    "common_valid_predictor_pixels": int(common_valid_pixels),
    "invalid_predictor_pixels": int(invalid_pixels),
    "reference_stable_pixels": int(reference_stable_pixels),
    "reference_unstable_pixels": int(reference_unstable_pixels),
    "reference_total_pixels": int(reference_total_pixels),
    "ML_dataset_rows": int(ml_df.shape[0]),
    "ML_dataset_columns": int(ml_df.shape[1]),
    "ML_sample_rows": int(ml_sample.shape[0]),
    "training_samples": int(X_train.shape[0]),
    "testing_samples": int(X_test.shape[0]),
    "best_model": best_model_name
}

summary_df = pd.DataFrame([summary])
summary_path = TABLES_FOLDER / "workflow_summary_real_polygons.csv"
summary_df.to_csv(summary_path, index=False)

print("\nWorkflow summary:")
print(summary_df)
print("Saved workflow summary:", summary_path)

print("\n============================================================")
print("WORKFLOW WITH REAL TRAINING POLYGONS COMPLETED SUCCESSFULLY")
print("============================================================")
print("Processed rasters saved to:")
print(PROCESSED_FOLDER)
print("\nOutput rasters saved to:")
print(RASTERS_FOLDER)
print("\nTables saved to:")
print(TABLES_FOLDER)
print("\nFigures saved to:")
print(FIGURES_FOLDER)
print("============================================================")

