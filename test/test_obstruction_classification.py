import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString

from src.raster_processing import classify_obstruction_types


def create_classification_rasters(tmp_path):
    transform = from_origin(0, 4, 1, 1)
    profile = {
        "driver": "GTiff",
        "height": 4,
        "width": 4,
        "count": 1,
        "crs": "EPSG:3857",
        "transform": transform,
    }

    dsm_path = tmp_path / "cluster0_DSM.tif"
    with rasterio.open(
        dsm_path,
        "w",
        **profile,
        dtype="float32",
        nodata=-9999,
    ) as dst:
        dst.write(np.zeros((4, 4), dtype="float32"), 1)

    building_values = np.zeros((4, 4), dtype="uint8")
    building_values[0, 0] = 1
    building_values[0, 2] = 255
    building_values[0, 3] = 2
    building_path = tmp_path / "cluster0_buildings.tif"
    with rasterio.open(
        building_path,
        "w",
        **profile,
        dtype="uint8",
        nodata=255,
    ) as dst:
        dst.write(building_values, 1)


def create_directional_inputs():
    rows = [
        (0, "obstruction", "complete", 10.0),
        (1, "obstruction", "complete", 5.0),
        (2, "unobstructed", "complete", 0.0),
        (3, "obstruction", "partial_missing", 10.0),
        (4, "missing_raster", "no_valid_raster", np.nan),
        (5, "obstruction", "complete", 10.0),
        (6, "obstruction", "complete", 10.0),
        (7, "obstruction", "complete", 10.0),
        (8, "obstruction", "complete", 10.0),
    ]
    directional = pd.DataFrame(
        [
            {
                "point_id": "tree-a",
                "source_point_row": 0,
                "cluster_id": 0 if azimuth < 8 else 1,
                "directional_azimuth": azimuth,
                "obstruction_angle_deg": angle,
                "angle_status": angle_status,
                "raster_status": raster_status,
            }
            for azimuth, angle_status, raster_status, angle in rows
        ]
    )

    endpoint_by_azimuth = {
        0: (0.5, 3.5),
        1: (1.5, 3.5),
        3: (0.5, 3.5),
        5: (2.5, 3.5),
        7: (4.5, 3.5),
        8: (3.5, 3.5),
    }
    line_rows = []
    for azimuth, (x, y) in endpoint_by_azimuth.items():
        cluster = 0 if azimuth < 8 else 1
        line_rows.append({
            "point_id": "tree-a",
            "src_row": 0,
            "cluster": cluster,
            "azimuth": azimuth,
            "geometry": LineString([(0.5, 3.5), (x, y)]),
        })
    lines = gpd.GeoDataFrame(line_rows, geometry="geometry", crs="EPSG:3857")
    return directional, lines


def test_classifies_endpoint_pixels_and_retains_unknown_directions(tmp_path):
    create_classification_rasters(tmp_path)
    directional, lines = create_directional_inputs()

    classified, report = classify_obstruction_types(
        directional,
        lines,
        raster_dir=tmp_path,
    )

    assert len(classified) == len(directional)
    assert classified.loc[0, "obstruction_type"] == "building"
    assert classified.loc[1, "obstruction_type"] == "non_building"
    assert classified.loc[2, "obstruction_type"] == "none"
    assert classified.loc[3, "obstruction_type"] == "unknown"
    assert (
        classified.loc[3, "obstruction_type_status"]
        == "incomplete_obstruction_coverage"
    )
    assert classified.loc[4, "obstruction_type"] == "unknown"
    assert classified.loc[5, "obstruction_type"] == "unknown"
    assert (
        classified.loc[5, "obstruction_type_status"]
        == "building_raster_nodata"
    )
    assert (
        classified.loc[6, "obstruction_type_status"]
        == "missing_obstruction_line"
    )
    assert (
        classified.loc[7, "obstruction_type_status"]
        == "obstruction_endpoint_outside_raster"
    )
    assert classified.loc[8, "obstruction_type"] == "unknown"
    assert (
        classified.loc[8, "obstruction_type_status"]
        == "missing_building_raster"
    )
    assert report["classification_counts"] == {
        "building": 1,
        "non_building": 1,
        "none": 1,
        "unknown": 6,
    }
    assert report["unknown_reasons"]["incomplete_obstruction_coverage"] == 1
    assert report["raster_issues"][0]["cluster_id"] == 1


def test_classification_exports_require_explicit_overwrite(tmp_path):
    create_classification_rasters(tmp_path)
    directional, lines = create_directional_inputs()
    output_dir = tmp_path / "exports"

    _, report = classify_obstruction_types(
        directional,
        lines,
        raster_dir=tmp_path,
        export_results=True,
        output_dir=output_dir,
        output_format="both",
    )

    assert (output_dir / "classified_obstruction_angles.csv").is_file()
    assert (output_dir / "classified_obstruction_angles.parquet").is_file()
    assert len(report["exported_paths"]) == 2

    try:
        classify_obstruction_types(
            directional,
            lines,
            raster_dir=tmp_path,
            export_results=True,
            output_dir=output_dir,
            output_format="parquet",
        )
    except FileExistsError:
        pass
    else:
        raise AssertionError("Existing exports must not be overwritten silently")
