import json

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from pyproj import Geod, Proj, Transformer
from shapely.geometry import box

from src.solar_processing import calculate_solar_availability_index


def create_sai_inputs(
    solar_azimuths=(0, 90, 180, 270, 45),
    solar_elevations=(30, 30, 30, 30, 25),
):
    timestamps = pd.date_range(
        "2026-06-21 12:00",
        periods=len(solar_azimuths),
        freq="10min",
        tz="America/New_York",
        name="timestamp",
    )
    points = gpd.GeoDataFrame(
        {"id": ["tree-1"]},
        geometry=gpd.points_from_xy([5], [5]),
        crs="EPSG:3857",
    )
    points.index = [47]
    bboxes = gpd.GeoDataFrame(
        {"cluster": [0]},
        geometry=[box(0, 0, 10, 10)],
        crs="EPSG:3857",
    )
    locations = pd.DataFrame({
        "cluster_id": [0],
        "projected_x": [5.0],
        "projected_y": [5.0],
        "longitude": [0.0000449],
        "latitude": [0.0000449],
        "projected_crs": ["EPSG:3857"],
    })
    azimuth = pd.DataFrame(
        {"cluster0": np.asarray(solar_azimuths, dtype="float32")},
        index=timestamps,
    )
    elevation = pd.DataFrame(
        {"cluster0": np.asarray(solar_elevations, dtype="float32")},
        index=timestamps,
    )

    directional_rows = []
    for direction in range(360):
        directional_rows.append({
            "point_id": "tree-1",
            "cluster_id": 0,
            "directional_azimuth": direction,
            "obstruction_angle_deg": 0.0,
            "angle_status": "unobstructed",
            "raster_status": "complete",
            "obstruction_type": "none",
        })
    overrides = {
        0: (40.0, "obstruction", "complete", "building"),
        90: (20.0, "obstruction", "complete", "unknown"),
        180: (40.0, "obstruction", "complete", "non_building"),
        270: (30.0, "obstruction", "complete", "unknown"),
        45: (10.0, "obstruction", "partial_missing", "building"),
    }
    for direction, values in overrides.items():
        angle, angle_status, raster_status, obstruction_type = values
        directional_rows[direction].update({
            "obstruction_angle_deg": angle,
            "angle_status": angle_status,
            "raster_status": raster_status,
            "obstruction_type": obstruction_type,
        })
    directional = pd.DataFrame(directional_rows)
    return points, directional, azimuth, elevation, bboxes, locations


def calculate(points, directional, azimuth, elevation, bboxes, locations, **kwargs):
    return calculate_solar_availability_index(
        points,
        directional,
        azimuth,
        elevation,
        bboxes,
        locations,
        obstruction_north_correction_degrees=0.0,
        **kwargs,
    )


def test_binary_and_weighted_scores_use_distinct_documented_denominators():
    inputs = create_sai_inputs()

    summary, details, report = calculate(
        *inputs,
        detail_point_ids=["tree-1"],
    )

    result = summary.iloc[0]
    assert len(summary) == 1
    assert summary.crs == "EPSG:3857"
    assert result["sai_cluster_id"] == 0
    assert result["eligible_timestamp_count"] == 5
    assert result["partial_coverage_timestamp_count"] == 1
    assert result["unknown_type_shaded_timestamp_count"] == 1
    assert result["binary_denominator_timestamp_count"] == 4
    assert result["weighted_denominator_timestamp_count"] == 3
    assert result["sai_binary"] == pytest.approx(0.25)
    assert result["sai_weighted"] == pytest.approx(0.5)
    assert result["binary_coverage_fraction"] == pytest.approx(0.8)
    assert result["weighted_coverage_fraction"] == pytest.approx(0.6)
    assert result["sai_status"] == (
        "partial_coverage_and_unknown_obstruction_types"
    )
    assert report["partial_coverage_point_timestamp_observations"] == 1
    assert report["unknown_type_shaded_point_timestamp_observations"] == 1
    assert len(details) == 5
    assert details.loc[0, "binary_availability"] == 0
    assert details.loc[0, "weighted_availability"] == 0
    assert details.loc[1, "binary_availability"] == 1
    assert details.loc[1, "weighted_availability"] == 1
    assert pd.isna(details.loc[3, "weighted_availability"])
    assert details.loc[3, "analysis_status"] == "unknown_type_shaded"
    assert details.loc[4, "analysis_status"] == (
        "partial_obstruction_coverage"
    )


@pytest.mark.parametrize(
    ("solar_azimuth", "expected_direction"),
    [(0.5, 1), (359.5, 0)],
)
def test_azimuth_lookup_rounds_half_up_and_wraps_at_north(
    solar_azimuth,
    expected_direction,
):
    inputs = create_sai_inputs(
        solar_azimuths=(solar_azimuth,),
        solar_elevations=(30,),
    )
    points, directional, azimuth, elevation, bboxes, locations = inputs
    directional.loc[directional["directional_azimuth"] == 0, [
        "obstruction_angle_deg",
        "angle_status",
        "obstruction_type",
    ]] = [40.0, "obstruction", "building"]

    summary, details, _ = calculate(
        points,
        directional,
        azimuth,
        elevation,
        bboxes,
        locations,
        detail_point_ids=["tree-1"],
    )

    assert details.loc[0, "obstruction_grid_azimuth"] == expected_direction
    expected_score = 1.0 if expected_direction == 1 else 0.0
    assert summary.loc[0, "sai_binary"] == expected_score


def test_true_north_uses_local_grid_convergence_for_direction_lookup():
    crs = "EPSG:32619"
    x, y = 332_000.0, 4_692_000.0
    to_geographic = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    longitude, latitude = to_geographic.transform(x, y)
    north_longitude, north_latitude, _ = Geod(ellps="WGS84").fwd(
        longitude,
        latitude,
        0,
        100,
    )
    to_projected = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    north_x, north_y = to_projected.transform(
        north_longitude,
        north_latitude,
    )
    true_north_grid_bearing = np.degrees(
        np.arctan2(north_x - x, north_y - y)
    ) % 360
    expected_direction = int(np.floor(true_north_grid_bearing + 0.5)) % 360
    convergence = Proj(crs).get_factors(
        longitude,
        latitude,
    ).meridian_convergence
    assert expected_direction == int(np.floor(-convergence + 0.5)) % 360

    timestamps = pd.DatetimeIndex(
        ["2026-06-21 12:00"],
        tz="UTC",
        name="timestamp",
    )
    points = gpd.GeoDataFrame(
        {"id": ["north-test"]},
        geometry=gpd.points_from_xy([x], [y]),
        crs=crs,
    )
    bboxes = gpd.GeoDataFrame(
        {"cluster": [0]},
        geometry=[box(x - 100, y - 100, x + 100, y + 100)],
        crs=crs,
    )
    locations = pd.DataFrame({
        "cluster_id": [0],
        "projected_crs": [crs],
    })
    azimuth = pd.DataFrame({"cluster0": [0.0]}, index=timestamps)
    elevation = pd.DataFrame({"cluster0": [30.0]}, index=timestamps)
    directional = pd.DataFrame([
        {
            "point_id": "north-test",
            "cluster_id": 0,
            "directional_azimuth": direction,
            "obstruction_angle_deg": (
                40.0 if direction == expected_direction else 0.0
            ),
            "angle_status": (
                "obstruction" if direction == expected_direction else "unobstructed"
            ),
            "raster_status": "complete",
            "obstruction_type": (
                "building" if direction == expected_direction else "none"
            ),
        }
        for direction in range(360)
    ])

    summary, details, _ = calculate(
        points,
        directional,
        azimuth,
        elevation,
        bboxes,
        locations,
        detail_point_ids=["north-test"],
    )

    assert details.loc[0, "obstruction_grid_azimuth"] == expected_direction
    assert summary.loc[0, "sai_binary"] == 0.0


def test_retains_points_without_rasters_or_unique_bbox_assignment():
    inputs = create_sai_inputs(
        solar_azimuths=(0,),
        solar_elevations=(30,),
    )
    points, directional, azimuth, elevation, bboxes, locations = inputs
    points = gpd.GeoDataFrame(
        {"id": ["tree-1", "cluster-1-tree", "outside"]},
        geometry=gpd.points_from_xy([5, 25, 40], [5, 25, 40]),
        crs="EPSG:3857",
    )
    bboxes = gpd.GeoDataFrame(
        {"cluster": [0, 1]},
        geometry=[box(0, 0, 10, 10), box(20, 20, 30, 30)],
        crs="EPSG:3857",
    )
    locations = pd.DataFrame({
        "cluster_id": [0, 1],
        "projected_crs": ["EPSG:3857", "EPSG:3857"],
    })
    azimuth["cluster1"] = azimuth["cluster0"]
    elevation["cluster1"] = elevation["cluster0"]

    summary, _, report = calculate(
        points,
        directional,
        azimuth,
        elevation,
        bboxes,
        locations,
    )

    assert len(summary) == 3
    assert summary["id"].tolist() == ["tree-1", "cluster-1-tree", "outside"]
    assert summary.loc[0, "sai_status"] == "complete"
    assert summary.loc[1, "sai_status"] == "missing_obstruction_data"
    assert pd.isna(summary.loc[1, "sai_weighted"])
    assert summary.loc[2, "sai_status"] == "no_cluster_assignment"
    assert pd.isna(summary.loc[2, "sai_binary"])
    assert report["point_status_counts"]["missing_obstruction_data"] == 1


def test_solar_elevation_threshold_is_inclusive_and_horizon_is_excluded():
    inputs = create_sai_inputs(
        solar_azimuths=(90, 90, 90),
        solar_elevations=(19.9, 20.0, 0.0),
    )
    points, directional, azimuth, elevation, bboxes, locations = inputs
    summary, _, _ = calculate(
        points,
        directional,
        azimuth,
        elevation,
        bboxes,
        locations,
        solar_elevation_threshold_deg=20.0,
    )

    result = summary.iloc[0]
    assert result["eligible_timestamp_count"] == 1
    assert result["binary_denominator_timestamp_count"] == 1
    assert result["binary_shaded_timestamp_count"] == 1
    assert result["sai_binary"] == 0.0
    assert pd.isna(result["sai_weighted"])


def test_incomplete_360_direction_table_is_not_partially_scored():
    inputs = create_sai_inputs(solar_azimuths=(90,), solar_elevations=(30,))
    points, directional, azimuth, elevation, bboxes, locations = inputs
    directional = directional.loc[
        directional["directional_azimuth"] != 359
    ].copy()

    summary, _, _ = calculate(
        points,
        directional,
        azimuth,
        elevation,
        bboxes,
        locations,
    )

    result = summary.iloc[0]
    assert result["sai_status"] == "incomplete_directional_records"
    assert result["eligible_timestamp_count"] == 1
    assert result["other_invalid_timestamp_count"] == 1
    assert pd.isna(result["sai_binary"])
    assert pd.isna(result["sai_weighted"])


def test_sai_exports_summary_details_metadata_and_protects_existing_files(
    tmp_path,
):
    inputs = create_sai_inputs(solar_azimuths=(90,), solar_elevations=(30,))
    output_dir = tmp_path / "sai"

    _, _, report = calculate(
        *inputs,
        detail_point_ids=["tree-1"],
        export_results=True,
        output_dir=output_dir,
        file_format="both",
    )

    assert set(report["exported_paths"]) == {
        "summary_csv",
        "summary_parquet",
        "details_csv",
        "details_parquet",
        "metadata",
    }
    metadata = json.loads(
        (output_dir / "solar_availability_metadata.json").read_text()
    )
    assert metadata["non_building_shade_weight"] == 0.5
    assert metadata["obstruction_north_correction_degrees"] == 0.0
    assert "unknown building type" in metadata["unknown_type_handling"]
    with pytest.raises(FileExistsError):
        calculate(
            *inputs,
            detail_point_ids=["tree-1"],
            export_results=True,
            output_dir=output_dir,
            file_format="both",
        )
