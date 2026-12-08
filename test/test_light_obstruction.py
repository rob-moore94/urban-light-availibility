from pathlib import Path
import shutil

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box
from pyproj import Transformer

from src.raster_processing import (
    calculate_light_obstruction_angles,
    calculate_light_obstruction_angles_by_cluster,
    finalize_ept_cluster,
)


def create_rasters(tmp_path):
    dem_path = tmp_path / "dem.tif"
    dsm_path = tmp_path / "dsm.tif"
    transform = from_origin(0, 10, 1, 1)

    dem = np.zeros((10, 10), dtype="float32")
    dsm = np.zeros((10, 10), dtype="float32")
    dsm[5:7, 5:7] = 10.0
    dsm[7:, :] = 2.0

    profile = {
        "driver": "GTiff",
        "height": 10,
        "width": 10,
        "count": 1,
        "dtype": "float32",
        "crs": "EPSG:32619",
        "transform": transform,
        "nodata": -9999,
    }

    with rasterio.open(dem_path, "w", **profile) as dst:
        dst.write(dem, 1)
    with rasterio.open(dsm_path, "w", **profile) as dst:
        dst.write(dsm, 1)

    return dem_path, dsm_path


def test_universal_parameters_create_360_records(tmp_path):
    dem_path, dsm_path = create_rasters(tmp_path)
    points = gpd.GeoDataFrame(
        {"point_id": ["a"]},
        geometry=gpd.points_from_xy([3.5], [4.5]),
        crs="EPSG:32619",
    )

    result, report = calculate_light_obstruction_angles(
        points,
        dem_path,
        dsm_path,
        reference_height=1.0,
        min_search_distance=3.0,
        max_search_distance=20.0,
    )

    assert len(result) == 360
    assert report["omitted_points"] == 0
    assert set(result["directional_azimuth"]) == set(range(360))
    assert result.crs == "EPSG:32619"
    assert result["reference_elevation_m"].unique().tolist() == [1.0]


def test_column_parameters_and_grid_north(tmp_path):
    dem_path, dsm_path = create_rasters(tmp_path)
    points = gpd.GeoDataFrame(
        {
            "point_id": ["a", "b"],
            "ref_m": [1.0, 2.0],
            "min_m": [3.0, 4.0],
        },
        geometry=gpd.points_from_xy([5.5, 1.5], [5.5, 8.5]),
        crs="EPSG:32619",
    )

    result, report = calculate_light_obstruction_angles(
        points,
        dem_path,
        dsm_path,
        reference_height="ref_m",
        min_search_distance="min_m",
        max_search_distance=10.0,
        point_id_column="point_id",
    )

    assert len(result) == 720
    assert set(result["min_search_m"]) == {3.0, 4.0}
    north = result[(result["point_id"] == "a") & (
        result["directional_azimuth"] == 0
    )].iloc[0]
    east = result[(result["point_id"] == "a") & (
        result["directional_azimuth"] == 90
    )].iloc[0]
    assert north["raster_status"] in {"complete", "partial_missing", "no_valid_raster"}
    assert east["raster_status"] in {"complete", "partial_missing", "no_valid_raster"}


def test_search_distance_and_origin(tmp_path):
    dem_path, dsm_path = create_rasters(tmp_path)
    points = gpd.GeoDataFrame(
        {"point_id": ["a"]},
        geometry=gpd.points_from_xy([3.5], [4.5]),
        crs="EPSG:32619",
    )

    result, _ = calculate_light_obstruction_angles(
        points,
        dem_path,
        dsm_path,
        reference_height=2.0,
        min_search_distance=3.0,
        max_search_distance=5.0,
    )

    records = result[result["angle_status"] == "obstruction"]
    assert len(records) > 0
    assert records["horizontal_obstruction_distance_m"].min() >= 3.0
    assert records["horizontal_obstruction_distance_m"].max() <= 5.0
    assert (records["reference_elevation_m"] == 2.0).all()


def test_missing_origin_and_direction_states(tmp_path):
    dem_path, dsm_path = create_rasters(tmp_path)
    with rasterio.open(dem_path) as src:
        dem = src.read(1)
    dem[0, 0] = -9999
    profile = {
        "driver": "GTiff",
        "height": dem.shape[0],
        "width": dem.shape[1],
        "count": 1,
        "dtype": "float32",
        "crs": "EPSG:32619",
        "transform": from_origin(0, 10, 1, 1),
        "nodata": -9999,
    }
    dem_path2 = tmp_path / "dem_missing.tif"
    with rasterio.open(dem_path2, "w", **profile) as dst:
        dst.write(dem.astype("float32"), 1)

    points = gpd.GeoDataFrame(
        {"point_id": ["outside", "inside"]},
        geometry=gpd.points_from_xy([-5.0, 5.5], [5.0, 5.5]),
        crs="EPSG:32619",
    )
    result, report = calculate_light_obstruction_angles(
        points,
        dem_path2,
        dsm_path,
        reference_height=1.0,
        min_search_distance=3.0,
        max_search_distance=5.0,
        point_id_column="point_id",
    )

    assert report["omitted_points"] == 1
    assert report["omitted_point_ids"] == ["outside"]
    assert len(result) == 360
    assert "unobstructed" in set(result["angle_status"])


def test_missing_values_raise(tmp_path):
    dem_path, dsm_path = create_rasters(tmp_path)
    points = gpd.GeoDataFrame(
        {"ref_m": [np.nan]},
        geometry=gpd.points_from_xy([5.5], [5.5]),
        crs="EPSG:32619",
    )

    try:
        calculate_light_obstruction_angles(
            points,
            dem_path,
            dsm_path,
            reference_height="ref_m",
        )
    except ValueError:
        return
    raise AssertionError("Missing reference height should raise ValueError")


def test_weighted_mean_uses_zero_angles_and_east_west_weights(tmp_path):
    dem_path, dsm_path = create_rasters(tmp_path)
    points = gpd.GeoDataFrame(
        {"point_id": ["a"]},
        geometry=gpd.points_from_xy([5.5], [5.5]),
        crs="EPSG:32619",
    )

    result, _ = calculate_light_obstruction_angles(
        points,
        dem_path,
        dsm_path,
        reference_height=20.0,
        min_search_distance=3.0,
        max_search_distance=5.0,
    )

    angles = result["obstruction_angle_deg"].to_numpy().reshape(-1)
    valid = ~np.isnan(angles)
    east_or_west = (
        (np.arange(360) >= 45) & (np.arange(360) <= 135)
    ) | (
        (np.arange(360) >= 225) & (np.arange(360) <= 315)
    )
    weights = np.ones(360)
    weights[east_or_west] = 2.0
    weights[~valid] = 0.0
    expected = np.sum(angles[valid] * weights[valid]) / np.sum(weights[valid])

    assert np.allclose(result["w_mean_ang"], expected)


def test_finalize_retains_only_filled_dem_and_dsm_for_new_run(tmp_path):
    chunk_dir = tmp_path / "chunks" / "cluster0"
    chunk_dir.mkdir(parents=True)
    transform = from_origin(0, 16, 1, 1)
    profile = {
        "driver": "GTiff",
        "height": 16,
        "width": 16,
        "count": 1,
        "dtype": "float32",
        "crs": "EPSG:32619",
        "transform": transform,
        "nodata": -9999,
    }

    dem = np.ones((16, 16), dtype="float32")
    dem[1, 1] = -9999
    dsm = np.full((16, 16), 5, dtype="float32")
    for kind, array in (("DEM", dem), ("DSM", dsm)):
        with rasterio.open(chunk_dir / f"chunk0_{kind}.tif", "w", **profile) as dst:
            dst.write(array, 1)

    old_raw = tmp_path / "cluster0_DEM_raw.tif"
    old_raw.write_bytes(b"existing legacy file")
    chunks = gpd.GeoDataFrame(
        {"cluster": [0], "chunk_id": [0]},
        geometry=[box(0, 0, 16, 16)],
        crs="EPSG:32619",
    )
    report = pd.DataFrame([
        {"cluster": 0, "chunk_id": 0, "raster_type": kind, "success": True}
        for kind in ("DEM", "DSM")
    ])

    outputs = finalize_ept_cluster(
        chunks,
        report,
        cluster_id=0,
        output_dir=tmp_path,
        fill_distance=2,
    )

    assert set(outputs) == {"dem_filled", "dsm"}
    assert outputs["dem_filled"].name == "cluster0_DEM_filled.tif"
    assert outputs["dsm"].name == "cluster0_DSM.tif"
    assert not list(tmp_path.glob(".cluster0_DEM_raw_*.tif"))
    assert old_raw.read_bytes() == b"existing legacy file"
    with rasterio.open(outputs["dem_filled"]) as final_dem, \
         rasterio.open(outputs["dsm"]) as final_dsm:
        assert final_dem.crs == final_dsm.crs
        assert final_dem.transform == final_dsm.transform
        assert final_dem.res == final_dsm.res
        assert (final_dem.width, final_dem.height) == (
            final_dsm.width,
            final_dsm.height,
        )


def test_optional_exports_keep_full_csv_fields_and_stable_ids(tmp_path):
    dem_path, dsm_path = create_rasters(tmp_path)
    points = gpd.GeoDataFrame(
        {"tree_key": ["tree-7"]},
        geometry=gpd.points_from_xy([5.5], [5.5]),
        crs="EPSG:32619",
    )
    export_dir = tmp_path / "nested" / "light_obstruction"

    result, report = calculate_light_obstruction_angles(
        points,
        dem_path,
        dsm_path,
        reference_height=1.0,
        min_search_distance=3.0,
        max_search_distance=5.0,
        point_id_column="tree_key",
        export_results=True,
        output_dir=export_dir,
    )

    directional = pd.read_csv(export_dir / "directional_angles.csv")
    summary = pd.read_csv(export_dir / "point_summary.csv")
    lines = gpd.read_file(export_dir / "obstruction_lines.shp")

    assert len(result) == len(directional) == 360
    assert report["processed_points"] == 1
    assert directional["point_id"].unique().tolist() == ["tree-7"]
    assert "horizontal_obstruction_distance_m" in directional.columns
    assert "w_mean_ang" in directional.columns
    assert summary["point_id"].tolist() == ["tree-7"]
    assert "w_mean" in lines.columns
    assert "angle_deg" in lines.columns
    assert set(lines["point_id"]) == {"tree-7"}
    assert "unobstructed" in set(directional["angle_status"])


def test_cluster_processing_matches_single_cluster_results(tmp_path):
    dem_source, dsm_source = create_rasters(tmp_path)
    dem_path = tmp_path / "cluster0_DEM_filled.tif"
    dsm_path = tmp_path / "cluster0_DSM.tif"
    shutil.copy(dem_source, dem_path)
    shutil.copy(dsm_source, dsm_path)
    points = gpd.GeoDataFrame(
        {"tree_id": ["tree-1", "tree-2"]},
        geometry=gpd.points_from_xy([5.5, 5.5], [5.5, 5.5]),
        crs="EPSG:32619",
    )

    individual, _ = calculate_light_obstruction_angles(
        points,
        dem_path,
        dsm_path,
        reference_height=1.0,
        min_search_distance=3.0,
        max_search_distance=4.0,
        point_id_column="tree_id",
    )
    combined, report = calculate_light_obstruction_angles_by_cluster(
        points,
        reference_height=1.0,
        raster_dir=tmp_path,
        min_search_distance=3.0,
        max_search_distance=4.0,
        point_id_column="tree_id",
        export_results=True,
        output_dir=tmp_path / "combined_exports",
    )

    assert report["processed_points"] == 2
    assert report["omitted_points"] == 0
    assert len(combined) == 720
    assert combined.groupby("source_point_row").size().to_dict() == {
        0: 360,
        1: 360,
    }
    assert set(combined["cluster_id"]) == {0}
    for tree_id in points["tree_id"]:
        actual = combined.loc[combined["point_id"] == tree_id]
        expected = individual.loc[individual["point_id"] == tree_id]
        assert np.allclose(
            actual["obstruction_angle_deg"],
            expected["obstruction_angle_deg"],
            equal_nan=True,
        )
        assert np.allclose(
            actual["w_mean_ang"],
            expected["w_mean_ang"],
            equal_nan=True,
        )
    exported = pd.read_csv(
        tmp_path / "combined_exports" / "directional_angles.csv"
    )
    summary = pd.read_csv(tmp_path / "combined_exports" / "point_summary.csv")
    assert len(exported) == 720
    assert set(exported["cluster_id"]) == {0}
    assert set(summary["point_id"]) == {"tree-1", "tree-2"}


def test_cluster_overlap_assignment_and_missing_filled_dem(tmp_path):
    dem_source, dsm_source = create_rasters(tmp_path)
    shutil.copy(dem_source, tmp_path / "cluster0_DEM_filled.tif")
    shutil.copy(dem_source, tmp_path / "cluster1_DEM_filled.tif")
    shutil.copy(dsm_source, tmp_path / "cluster0_DSM.tif")
    shutil.copy(dsm_source, tmp_path / "cluster1_DSM.tif")
    points = gpd.GeoDataFrame(
        {"tree_id": ["tree-1"], "cluster": [1]},
        geometry=gpd.points_from_xy([5.5], [5.5]),
        crs="EPSG:32619",
    )

    assigned, report = calculate_light_obstruction_angles_by_cluster(
        points,
        reference_height=1.0,
        raster_dir=tmp_path,
        max_search_distance=4.0,
        point_id_column="tree_id",
    )
    assert len(assigned) == 360
    assert set(assigned["cluster_id"]) == {1}
    assert report["processed_points"] == 1

    no_assignment = points.drop(columns="cluster")
    ambiguous, ambiguous_report = calculate_light_obstruction_angles_by_cluster(
        no_assignment,
        reference_height=1.0,
        raster_dir=tmp_path,
        max_search_distance=4.0,
        point_id_column="tree_id",
    )
    assert ambiguous.empty
    assert ambiguous_report["omitted_points"] == 1
    assert ambiguous_report["issues"][0]["type"] == "ambiguous_raster_cluster"

    (tmp_path / "cluster2_DEM_raw.tif").write_bytes(b"legacy raw")
    shutil.copy(dsm_source, tmp_path / "cluster2_DSM.tif")
    points["cluster"] = 2
    missing, missing_report = calculate_light_obstruction_angles_by_cluster(
        points,
        reference_height=1.0,
        raster_dir=tmp_path,
        max_search_distance=4.0,
        point_id_column="tree_id",
    )
    assert missing.empty
    assert missing_report["omitted_points"] == 1
    assert any(
        pair["cluster_id"] == 2 and pair["raw_dem_present"]
        for pair in missing_report["missing_raster_pairs"]
    )


def test_cluster_processing_reports_insufficient_coverage_and_exports(tmp_path):
    dem_source, dsm_source = create_rasters(tmp_path)
    shutil.copy(dem_source, tmp_path / "cluster0_DEM_filled.tif")
    shutil.copy(dsm_source, tmp_path / "cluster0_DSM.tif")
    points = gpd.GeoDataFrame(
        {"tree_id": ["tree-edge"]},
        geometry=gpd.points_from_xy([5.5], [5.5]),
        crs="EPSG:32619",
    )

    results, report = calculate_light_obstruction_angles_by_cluster(
        points,
        reference_height=1.0,
        raster_dir=tmp_path,
        max_search_distance=6.0,
        point_id_column="tree_id",
        export_results=True,
        output_dir=tmp_path / "light_obstruction",
    )

    assert results.empty
    assert report["omitted_points"] == 1
    assert report["omitted_point_ids"] == ["tree-edge"]
    assert report["issues"][0]["type"] == "insufficient_raster_coverage"
    assert (tmp_path / "light_obstruction" / "directional_angles.csv").exists()


def test_cluster_processing_reprojects_results_to_input_crs(tmp_path):
    dem_source, dsm_source = create_rasters(tmp_path)
    shutil.copy(dem_source, tmp_path / "cluster0_DEM_filled.tif")
    shutil.copy(dsm_source, tmp_path / "cluster0_DSM.tif")
    to_geographic = Transformer.from_crs(
        "EPSG:32619",
        "EPSG:4326",
        always_xy=True,
    )
    longitude, latitude = to_geographic.transform(5.5, 5.5)
    points = gpd.GeoDataFrame(
        {"tree_id": ["tree-geo"]},
        geometry=gpd.points_from_xy([longitude], [latitude]),
        crs="EPSG:4326",
    )

    results, report = calculate_light_obstruction_angles_by_cluster(
        points,
        reference_height=1.0,
        raster_dir=tmp_path,
        max_search_distance=4.0,
        point_id_column="tree_id",
    )

    assert report["processed_points"] == 1
    assert results.crs == points.crs
    assert len(results) == 360
    assert set(results["point_id"]) == {"tree-geo"}


def test_cluster_processing_reports_misaligned_raster_pair(tmp_path):
    dem_source, dsm_source = create_rasters(tmp_path)
    shutil.copy(dem_source, tmp_path / "cluster0_DEM_filled.tif")
    with rasterio.open(dsm_source) as src:
        profile = src.profile.copy()
        profile["transform"] = from_origin(1, 10, 1, 1)
        data = src.read(1)
    with rasterio.open(tmp_path / "cluster0_DSM.tif", "w", **profile) as dst:
        dst.write(data, 1)
    points = gpd.GeoDataFrame(
        {"tree_id": ["tree-1"], "cluster": [0]},
        geometry=gpd.points_from_xy([5.5], [5.5]),
        crs="EPSG:32619",
    )

    results, report = calculate_light_obstruction_angles_by_cluster(
        points,
        reference_height=1.0,
        raster_dir=tmp_path,
        point_id_column="tree_id",
    )

    assert results.empty
    assert report["omitted_points"] == 1
    assert report["invalid_raster_pairs"][0]["cluster_id"] == 0
    assert "pixel alignment" in report["invalid_raster_pairs"][0]["error"]
