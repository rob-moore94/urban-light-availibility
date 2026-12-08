import json

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import rasterio
from pyproj import CRS, Transformer
from rasterio.transform import from_origin
from shapely.geometry import box
from shapely import transform as transform_geometry

import src.building_footprints as building


def create_test_rasters(directory, cluster_id=7):
    directory.mkdir(parents=True, exist_ok=True)
    dem_path = directory / f"cluster{cluster_id}_DEM_filled.tif"
    dsm_path = directory / f"cluster{cluster_id}_DSM.tif"
    profile = {
        "driver": "GTiff",
        "height": 16,
        "width": 16,
        "count": 1,
        "dtype": "float32",
        "crs": "EPSG:32619",
        "transform": from_origin(500000, 4700000, 1, 1),
        "nodata": -9999,
    }
    dem = np.zeros((16, 16), dtype="float32")
    dsm = np.full((16, 16), 10, dtype="float32")
    dsm[0, 0] = profile["nodata"]
    for path, values in ((dem_path, dem), (dsm_path, dsm)):
        with rasterio.open(path, "w", **profile) as output:
            output.write(values, 1)

    return dem_path, dsm_path


def create_test_cluster_bounds(path, inset=0):
    bounds = gpd.GeoDataFrame(
        {"cluster": [7], "n_points": [1]},
        geometry=[box(
            500000 + inset,
            4699984 + inset,
            500016 - inset,
            4700000 - inset,
        )],
        crs="EPSG:32619",
    )
    bounds.to_file(path, layer="clusters", driver="GPKG")
    return path


def create_source_geoparquet(path, x_offset=0):
    target_crs = CRS.from_epsg(32619)
    source_crs = CRS.from_epsg(4326)
    to_geographic = Transformer.from_crs(
        target_crs,
        source_crs,
        always_xy=True,
    ).transform
    target_polygons = [
        box(500002 + x_offset, 4699996, 500004 + x_offset, 4699998),
        box(500010 + x_offset, 4699988, 500012 + x_offset, 4699990),
        box(500100 + x_offset, 4699996, 500102 + x_offset, 4699998),
        box(500000.2 + x_offset, 4699996, 500000.8 + x_offset, 4699998),
    ]
    source_polygons = [
        transform_geometry(
            polygon,
            to_geographic,
            interleaved=False,
        )
        for polygon in target_polygons
    ]
    source_bounds = [polygon.bounds for polygon in source_polygons]
    bbox_type = pa.struct([
        pa.field("xmin", pa.float64()),
        pa.field("ymin", pa.float64()),
        pa.field("xmax", pa.float64()),
        pa.field("ymax", pa.float64()),
    ])
    bbox_values = pa.array([
        {
            "xmin": bounds[0],
            "ymin": bounds[1],
            "xmax": bounds[2],
            "ymax": bounds[3],
        }
        for bounds in source_bounds
    ], type=bbox_type)
    table = pa.table({
        "geometry": pa.array(
            [polygon.wkb for polygon in source_polygons],
            type=pa.binary(),
        ),
        "BUILD_ID": pa.array(        [1, 2, 3, 4], type=pa.int64()),
        "OCC_CLS": pa.array(
            ["Residential", "Agriculture", "Commercial", "Government"]
        ),
        "bbox": bbox_values,
    })
    geo_metadata = {
        "version": "1.1.0",
        "primary_column": "geometry",
        "columns": {
            "geometry": {
                "encoding": "WKB",
                "geometry_types": ["Polygon"],
                "crs": source_crs.to_json_dict(),
                "covering": {
                    "bbox": {
                        "xmin": ["bbox", "xmin"],
                        "ymin": ["bbox", "ymin"],
                        "xmax": ["bbox", "xmax"],
                        "ymax": ["bbox", "ymax"],
                    }
                },
            }
        },
    }
    table = table.replace_schema_metadata({
        b"geo": json.dumps(geo_metadata).encode()
    })
    pq.write_table(table, path, row_group_size=1)
    return path


class LocalRangeFile:
    def __init__(self, path, _session):
        self.file = open(path, "rb")
        self.bytes_read = 0
        self.closed = False

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.file.tell()

    def seek(self, offset, whence=0):
        return self.file.seek(offset, whence)

    def read(self, size=-1):
        data = self.file.read(size)
        self.bytes_read += len(data)
        return data

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)

    def close(self):
        self.file.close()
        self.closed = True


def test_download_queries_row_groups_and_reuses_clipped_output(
    tmp_path,
    monkeypatch,
):
    create_test_rasters(tmp_path)
    bbox_path = create_test_cluster_bounds(
        tmp_path / "clusters.gpkg",
        inset=1,
    )
    parquet_path = create_source_geoparquet(tmp_path / "buildings.parquet")
    monkeypatch.setattr(
        building,
        "_list_source_parquet_objects",
        lambda _session: [{
            "key": "geoparquet/test.parquet",
            "size": parquet_path.stat().st_size,
            "etag": "test-etag",
            "last_modified": "test-date",
        }],
    )
    monkeypatch.setattr(
        building,
        "_source_object_url",
        lambda _key: str(parquet_path),
    )
    monkeypatch.setattr(building, "_HTTPRangeFile", LocalRangeFile)

    output_dir = tmp_path / "footprints"
    report = building.download_building_footprints(
        bbox_path=bbox_path,
        raster_dir=tmp_path,
        output_dir=output_dir,
        cluster_ids=[7],
    )

    result = report.iloc[0]
    assert result["query_status"] == "success", result["error"]
    assert not result["bbox_covers_raster"]
    assert result["candidate_row_groups"] == 3
    assert result["source_features_intersecting"] == 3
    assert result["building_footprints_retrieved"] == 3

    output_path = output_dir / "cluster7_buildings.gpkg"
    footprints = gpd.read_file(output_path, layer="cluster7_buildings")
    assert set(footprints["OCC_CLS"]) == {
        "Residential",
        "Agriculture",
        "Government",
    }
    assert set(footprints["cluster_id"]) == {7}
    assert set(footprints.geom_type) == {"MultiPolygon"}
    assert footprints.crs == "EPSG:32619"
    assert "source_bbox_xmin" in footprints.columns

    def should_not_read(*_args, **_kwargs):
        raise AssertionError("A valid cached output should be reused")

    monkeypatch.setattr(building, "_HTTPRangeFile", should_not_read)
    cached = building.download_building_footprints(
        bbox_path=bbox_path,
        raster_dir=tmp_path,
        output_dir=output_dir,
        cluster_ids=[7],
    )
    assert bool(cached.iloc[0]["reused"])


def test_rasterization_matches_dsm_and_keeps_nodata_distinct(tmp_path):
    _, dsm_path = create_test_rasters(tmp_path)
    footprint_path = tmp_path / "local_buildings.gpkg"
    footprints = gpd.GeoDataFrame(
        {"BUILD_ID": [1]},
        geometry=[box(500002, 4699990, 500006, 4699994)],
        crs="EPSG:32619",
    )
    footprints.to_file(
        footprint_path,
        layer="buildings",
        driver="GPKG",
    )

    report = building.rasterize_building_footprints(
        building_footprints=footprint_path,
        raster_dir=tmp_path,
        footprint_dir=tmp_path / "footprint_report",
        output_dir=tmp_path / "output",
        cluster_ids=[7],
    )
    result = report.iloc[0]
    output_path = tmp_path / "output" / "cluster7_buildings.tif"
    with rasterio.open(dsm_path) as dsm, rasterio.open(output_path) as raster:
        assert raster.crs == dsm.crs
        assert raster.transform == dsm.transform
        assert raster.bounds == dsm.bounds
        assert (raster.width, raster.height) == (dsm.width, dsm.height)
        assert raster.dtypes == ("uint8",)
        assert raster.nodata == 255
        assert set(np.unique(raster.read(1))) == {0, 1, 255}
    assert result["raster_status"] == "success"
    assert result["grid_alignment_valid"]
    assert result["building_pixel_count"] > 0
    assert result["nodata_pixel_count"] == 1
    assert result["valid_pixel_count"] == 16 * 16 - 1


def test_all_touched_includes_more_boundary_pixels(tmp_path):
    create_test_rasters(tmp_path)
    footprint_path = tmp_path / "local_buildings.gpkg"
    footprints = gpd.GeoDataFrame(
        {"BUILD_ID": [1]},
        geometry=[box(500002.2, 4699990.2, 500006.2, 4699994.2)],
        crs="EPSG:32619",
    )
    footprints.to_file(
        footprint_path,
        layer="buildings",
        driver="GPKG",
    )
    center_report = building.rasterize_building_footprints(
        building_footprints=footprint_path,
        raster_dir=tmp_path,
        footprint_dir=tmp_path / "center_report",
        output_dir=tmp_path / "center",
        cluster_ids=[7],
        all_touched=False,
    )
    touched_report = building.rasterize_building_footprints(
        building_footprints=footprint_path,
        raster_dir=tmp_path,
        footprint_dir=tmp_path / "touched_report",
        output_dir=tmp_path / "touched",
        cluster_ids=[7],
        all_touched=True,
    )
    assert (
        touched_report.iloc[0]["building_pixel_count"]
        > center_report.iloc[0]["building_pixel_count"]
    )


def test_failed_acquisition_cannot_be_rasterized_as_no_buildings(tmp_path):
    create_test_rasters(tmp_path)
    footprint_dir = tmp_path / "footprints"
    footprint_dir.mkdir()
    stale = gpd.GeoDataFrame(
        {"cluster_id": [7]},
        geometry=[box(500002, 4699990, 500006, 4699994)],
        crs="EPSG:32619",
    )
    stale.to_file(
        footprint_dir / "cluster7_buildings.gpkg",
        layer="cluster7_buildings",
        driver="GPKG",
    )
    pd.DataFrame([
        {"cluster_id": 7, "query_status": "failed"}
    ]).to_csv(footprint_dir / "building_footprints_report.csv", index=False)

    report = building.rasterize_building_footprints(
        raster_dir=tmp_path,
        footprint_dir=footprint_dir,
        output_dir=tmp_path / "output",
        cluster_ids=[7],
    )
    assert report.iloc[0]["raster_status"] == "incomplete_footprint_query"
    assert not (tmp_path / "output" / "cluster7_buildings.tif").exists()


def test_successful_empty_query_produces_valid_non_building_cells(
    tmp_path,
    monkeypatch,
):
    create_test_rasters(tmp_path)
    bbox_path = create_test_cluster_bounds(tmp_path / "clusters.gpkg")
    parquet_path = create_source_geoparquet(
        tmp_path / "buildings.parquet",
        x_offset=1000,
    )
    monkeypatch.setattr(
        building,
        "_list_source_parquet_objects",
        lambda _session: [{
            "key": "geoparquet/test.parquet",
            "size": parquet_path.stat().st_size,
            "etag": "test-etag",
            "last_modified": "test-date",
        }],
    )
    monkeypatch.setattr(
        building,
        "_source_object_url",
        lambda _key: str(parquet_path),
    )
    monkeypatch.setattr(building, "_HTTPRangeFile", LocalRangeFile)
    footprint_dir = tmp_path / "footprints"
    acquired = building.download_building_footprints(
        bbox_path=bbox_path,
        raster_dir=tmp_path,
        output_dir=footprint_dir,
        cluster_ids=[7],
    )
    assert acquired.iloc[0]["query_status"] == "no_buildings"
    assert acquired.iloc[0]["building_footprints_retrieved"] == 0

    rasterized = building.rasterize_building_footprints(
        raster_dir=tmp_path,
        footprint_dir=footprint_dir,
        output_dir=tmp_path / "output",
        cluster_ids=[7],
    )
    assert rasterized.iloc[0]["raster_status"] == "success"
    assert rasterized.iloc[0]["building_pixel_count"] == 0
    assert rasterized.iloc[0]["non_building_pixel_count"] == 16 * 16 - 1
    with rasterio.open(tmp_path / "output" / "cluster7_buildings.tif") as raster:
        assert raster.nodata == 255
        assert set(np.unique(raster.read(1))) == {0, 255}


def test_http_reader_rejects_non_range_server_response():
    class Response:
        status_code = 200
        headers = {"Content-Length": "10"}
        content = b"entire-file"

        def raise_for_status(self):
            return None

    class Session:
        def head(self, *_args, **_kwargs):
            return Response()

        def get(self, *_args, **_kwargs):
            return Response()

    reader = building._HTTPRangeFile("https://example.test/data.parquet", Session())
    with pytest.raises(OSError, match="did not honor"):
        reader.read(4)


def test_download_does_not_substitute_an_unfilled_dem(tmp_path, monkeypatch):
    filled_dem_path, dsm_path = create_test_rasters(tmp_path)
    filled_dem_path.unlink()
    raw_dem = tmp_path / "cluster7_DEM_raw.tif"
    raw_dem.write_bytes(b"legacy raw DEM placeholder")
    bbox_path = create_test_cluster_bounds(tmp_path / "clusters.gpkg")
    monkeypatch.setattr(
        building,
        "_list_source_parquet_objects",
        lambda _session: [{
            "key": "geoparquet/test.parquet",
            "size": 1,
            "etag": "test-etag",
            "last_modified": "test-date",
        }],
    )

    report = building.download_building_footprints(
        bbox_path=bbox_path,
        raster_dir=tmp_path,
        output_dir=tmp_path / "footprints",
        cluster_ids=[7],
    )

    assert report.iloc[0]["query_status"] == "missing_raster_pair"
    assert not (tmp_path / "footprints" / "cluster7_buildings.gpkg").exists()
    assert raw_dem.read_bytes() == b"legacy raw DEM placeholder"
    assert dsm_path.is_file()
