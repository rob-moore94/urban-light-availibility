"""Cloud acquisition and grid-aligned rasterization of building footprints."""

import hashlib
import io
import json
import math
import os
import tempfile
from pathlib import Path
from urllib.parse import quote
import xml.etree.ElementTree as ET

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import rasterio
import requests
from pyproj import CRS
from rasterio.warp import transform_bounds
from rasterio.features import rasterize
from shapely.geometry import MultiPolygon, box


_SOURCE_PRODUCT_URL = "https://data.source.coop/wherobots/usa-structures"
_SOURCE_LIST_URL = _SOURCE_PRODUCT_URL
_SOURCE_GEOPARQUET_PREFIX = "geoparquet/"
_SOURCE_CRS = CRS.from_epsg(4326)
_LIST_XML_NAMESPACE = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
_REPORT_NAME = "building_footprints_report.csv"


class _HTTPRangeFile(io.RawIOBase):
    """Provide a seekable file interface backed only by HTTP byte ranges."""

    def __init__(
        self,
        url,
        session,
        max_request_bytes=8 * 1024 * 1024,
        max_read_bytes=256 * 1024 * 1024,
    ):
        self.url = url
        self.session = session
        self.max_request_bytes = max_request_bytes
        self.max_read_bytes = max_read_bytes
        self.position = 0
        self.bytes_read = 0
        response = session.head(
            url,
            headers={"Accept-Encoding": "identity"},
            timeout=30,
        )
        response.raise_for_status()
        try:
            self.size = int(response.headers["Content-Length"])
        except (KeyError, ValueError) as exc:
            raise OSError("Remote Parquet object has no valid Content-Length") from exc

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            position = offset
        elif whence == io.SEEK_CUR:
            position = self.position + offset
        elif whence == io.SEEK_END:
            position = self.size + offset
        else:
            raise ValueError(f"Unsupported seek mode: {whence}")
        if position < 0:
            raise ValueError("Cannot seek before the start of the remote object")
        self.position = position
        return self.position

    def read(self, size=-1):
        if size is None or size < 0:
            size = self.size - self.position
            if size > self.max_read_bytes:
                raise OSError(
                    "Refusing an unbounded read of a large remote Parquet object"
                )
        if size > self.max_read_bytes:
            raise OSError(
                f"Refusing an oversized remote read ({size:,} bytes)"
            )
        size = min(size, self.size - self.position)
        if size <= 0:
            return b""

        chunks = []
        remaining = size
        while remaining:
            request_size = min(remaining, self.max_request_bytes)
            start = self.position
            end = start + request_size - 1
            response = self.session.get(
                self.url,
                headers={
                    "Range": f"bytes={start}-{end}",
                    "Accept-Encoding": "identity",
                },
                timeout=(15, 120),
            )
            response.raise_for_status()
            content_range = response.headers.get("Content-Range", "")
            if (
                response.status_code != 206
                or content_range != f"bytes {start}-{end}/{self.size}"
                or len(response.content) != request_size
            ):
                raise OSError(
                    "Source server did not honor the requested Parquet byte range"
                )
            chunks.append(response.content)
            self.position += request_size
            self.bytes_read += request_size
            remaining -= request_size
        return b"".join(chunks)

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def _list_source_parquet_objects(session):
    """List every current GeoParquet object and return its source metadata."""
    objects = []
    continuation_token = None

    while True:
        params = {
            "prefix": _SOURCE_GEOPARQUET_PREFIX,
            "list-type": "2",
        }
        if continuation_token:
            params["continuation-token"] = continuation_token
        response = session.get(_SOURCE_LIST_URL, params=params, timeout=30)
        response.raise_for_status()
        root = ET.fromstring(response.content)
        for item in root.findall("s:Contents", _LIST_XML_NAMESPACE):
            key = item.findtext("s:Key", namespaces=_LIST_XML_NAMESPACE)
            if not key or not key.lower().endswith(".parquet"):
                continue
            objects.append({
                "key": key,
                "size": int(
                    item.findtext("s:Size", namespaces=_LIST_XML_NAMESPACE)
                ),
                "etag": item.findtext("s:ETag", namespaces=_LIST_XML_NAMESPACE),
                "last_modified": item.findtext(
                    "s:LastModified", namespaces=_LIST_XML_NAMESPACE
                ),
            })

        if root.findtext("s:IsTruncated", namespaces=_LIST_XML_NAMESPACE) != "true":
            break
        continuation_token = root.findtext(
            "s:NextContinuationToken", namespaces=_LIST_XML_NAMESPACE
        )
        if not continuation_token:
            raise OSError("Source listing was truncated without a continuation token")

    if not objects:
        raise OSError("The Source Cooperative GeoParquet listing contained no files")
    return sorted(objects, key=lambda item: item["key"])


def _source_inventory_hash(objects):
    inventory = [
        (item["key"], item["size"], item["etag"], item["last_modified"])
        for item in objects
    ]
    return hashlib.sha256(
        json.dumps(inventory, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()


def _source_object_url(key):
    encoded_key = quote(key, safe="/=._-")
    return f"https://data.source.coop/wherobots/{encoded_key}"


def _geo_metadata_crs(parquet_file):
    metadata = parquet_file.schema_arrow.metadata or {}
    geo_metadata = metadata.get(b"geo")
    if not geo_metadata:
        raise ValueError("Parquet object is missing GeoParquet metadata")
    geo_metadata = json.loads(geo_metadata)
    primary_column = geo_metadata.get("primary_column")
    column_metadata = geo_metadata.get("columns", {}).get(primary_column, {})
    crs_metadata = column_metadata.get("crs")
    if crs_metadata is None:
        return CRS.from_user_input("OGC:CRS84")
    return CRS.from_json_dict(crs_metadata)


def _bbox_row_group_statistics(row_group):
    statistics = {}
    for column_index in range(row_group.num_columns):
        column = row_group.column(column_index)
        if not column.path_in_schema.startswith("bbox.") or not column.statistics:
            continue
        field_name = column.path_in_schema.rsplit(".", 1)[-1]
        statistics[field_name] = (
            column.statistics.min,
            column.statistics.max,
        )
    required = {"xmin", "ymin", "xmax", "ymax"}
    if not required.issubset(statistics):
        raise ValueError("Parquet row group is missing bbox covering statistics")
    if any(
        value is None or not math.isfinite(float(value))
        for limits in statistics.values()
        for value in limits
    ):
        raise ValueError("Parquet row-group bbox statistics are invalid")
    return statistics


def _row_group_intersects(statistics, query_bounds):
    min_x, min_y, max_x, max_y = query_bounds
    return (
        statistics["xmin"][0] <= max_x
        and statistics["xmax"][1] >= min_x
        and statistics["ymin"][0] <= max_y
        and statistics["ymax"][1] >= min_y
    )


def _raster_pair(cluster_id, raster_dir):
    filled_dem_candidates = [
        raster_dir / f"cluster{cluster_id}_DEM_filled.tif",
        raster_dir / f"cluster{cluster_id}_DEMfilled.tif",
    ]
    filled_dems = [path for path in filled_dem_candidates if path.is_file()]
    dsm_path = raster_dir / f"cluster{cluster_id}_DSM.tif"
    if len(filled_dems) > 1:
        raise ValueError(
            f"Multiple filled DEMs found for cluster {cluster_id}"
        )
    if not filled_dems or not dsm_path.is_file():
        return None

    dem_path = filled_dems[0]
    with rasterio.open(dem_path) as dem, rasterio.open(dsm_path) as dsm:
        if dem.crs is None or dsm.crs is None:
            raise ValueError(f"Cluster {cluster_id} raster CRS is missing")
        if (
            dem.crs != dsm.crs
            or dem.transform != dsm.transform
            or dem.res != dsm.res
            or dem.bounds != dsm.bounds
            or (dem.width, dem.height) != (dsm.width, dsm.height)
        ):
            raise ValueError(f"Cluster {cluster_id} DEM and DSM grids do not match")
        raster_crs = CRS.from_user_input(dsm.crs)
        if not raster_crs.is_projected:
            raise ValueError(f"Cluster {cluster_id} raster CRS must be projected")
        if (
            not raster_crs.axis_info
            or raster_crs.axis_info[0].unit_conversion_factor is None
            or not math.isclose(
                raster_crs.axis_info[0].unit_conversion_factor,
                1.0,
                rel_tol=0,
                abs_tol=1e-12,
            )
        ):
            raise ValueError(
                f"Cluster {cluster_id} raster CRS must use meter units"
            )
        bounds = tuple(dsm.bounds)
        transform = tuple(dsm.transform)
        width, height = dsm.width, dsm.height

    return {
        "dem_path": dem_path,
        "dsm_path": dsm_path,
        "crs": raster_crs,
        "bounds": bounds,
        "transform": transform,
        "width": width,
        "height": height,
    }


def _cluster_query_geometry(bounds, raster_crs):
    raster_extent = box(*bounds)
    geographic_bounds = transform_bounds(
        raster_crs,
        _SOURCE_CRS,
        *bounds,
        densify_pts=41,
    )
    query_geometry = box(*geographic_bounds)
    return raster_extent, query_geometry


def _cluster_bbox_covers_raster(
    bbox_row,
    bbox_crs,
    raster_extent,
    raster_crs,
):
    bbox_geometry = bbox_row.geometry
    if bbox_geometry is None or bbox_geometry.is_empty:
        return False
    bbox_geometry = gpd.GeoSeries(
        [bbox_geometry],
        crs=bbox_crs,
    ).to_crs(raster_crs).iloc[0]
    return bbox_geometry.covers(raster_extent)


def _as_multipolygon(geometry):
    if geometry is None or geometry.is_empty:
        return None
    if geometry.geom_type == "Polygon":
        return MultiPolygon([geometry])
    if geometry.geom_type == "MultiPolygon":
        return geometry
    if geometry.geom_type == "GeometryCollection":
        polygons = []
        for part in geometry.geoms:
            if part.geom_type == "Polygon":
                polygons.append(part)
            elif part.geom_type == "MultiPolygon":
                polygons.extend(part.geoms)
        return MultiPolygon(polygons) if polygons else None
    return None


def _read_row_group_features(
    parquet_file,
    row_group_index,
    source_crs,
    query_geometry,
    target_crs,
    target_extent,
    cluster_id,
    batch_size=65_536,
):
    output_frames = []
    source_features_intersecting = 0
    clipped_non_polygon_features = 0
    column_names = parquet_file.schema_arrow.names

    for batch in parquet_file.iter_batches(
        batch_size=batch_size,
        row_groups=[row_group_index],
        columns=column_names,
    ):
        geometry_index = batch.schema.get_field_index("geometry")
        if geometry_index < 0:
            raise ValueError("GeoParquet object has no geometry column")
        geometries = gpd.GeoSeries.from_wkb(
            batch.column(geometry_index).to_pylist(),
            crs=source_crs,
        )
        intersects = geometries.intersects(query_geometry)
        selected_positions = np.flatnonzero(intersects.to_numpy())
        if selected_positions.size == 0:
            continue
        source_features_intersecting += int(selected_positions.size)

        data = {}
        bbox_index = batch.schema.get_field_index("bbox")
        for column_name in column_names:
            if column_name in {"geometry", "bbox"}:
                continue
            values = batch.column(column_name).to_pylist()
            data[column_name] = [values[index] for index in selected_positions]
        if bbox_index >= 0:
            bbox_column = batch.column(bbox_index)
            for field_name in ("xmin", "ymin", "xmax", "ymax"):
                values = bbox_column.field(field_name).to_numpy(
                    zero_copy_only=False
                )
                data[f"source_bbox_{field_name}"] = values[selected_positions]

        selected_geometry = geometries.iloc[selected_positions].reset_index(
            drop=True
        )
        selected = gpd.GeoDataFrame(
            pd.DataFrame(data),
            geometry=selected_geometry,
            crs=source_crs,
        ).to_crs(target_crs)
        clipped = selected.geometry.intersection(target_extent)
        polygonal_geometries = []
        retained_positions = []
        for position, geometry in enumerate(clipped):
            polygonal = _as_multipolygon(geometry)
            if polygonal is None or polygonal.is_empty or polygonal.area == 0:
                clipped_non_polygon_features += 1
                continue
            retained_positions.append(position)
            polygonal_geometries.append(polygonal)

        if retained_positions:
            retained = selected.iloc[retained_positions].copy()
            retained["cluster_id"] = int(cluster_id)
            retained.geometry = gpd.GeoSeries(
                polygonal_geometries,
                index=retained.index,
                crs=target_crs,
            )
            output_frames.append(retained)

    return (
        output_frames,
        source_features_intersecting,
        clipped_non_polygon_features,
    )


def _report_path(output_dir):
    return output_dir / _REPORT_NAME


def _raster_report_reset(cluster_id, raster_dir, status):
    output_path = Path(raster_dir) / f"cluster{cluster_id}_buildings.tif"
    return {
        "raster_status": status,
        "all_touched": np.nan,
        "building_pixel_count": np.nan,
        "non_building_pixel_count": np.nan,
        "nodata_pixel_count": np.nan,
        "valid_pixel_count": np.nan,
        "building_area_percent": np.nan,
        "raster_width": np.nan,
        "raster_height": np.nan,
        "raster_dtype": "",
        "raster_nodata_value": np.nan,
        "raster_crs": "",
        "raster_resolution": "",
        "raster_bounds": "",
        "grid_alignment_valid": np.nan,
        "output_raster_path": str(output_path) if status == "pending" else "",
    }


def _upsert_cluster_report(output_dir, updates):
    report_path = _report_path(output_dir)
    if report_path.exists():
        existing = pd.read_csv(report_path)
        records = {
            int(row["cluster_id"]): row.to_dict()
            for _, row in existing.iterrows()
        }
    else:
        records = {}
    for update in updates:
        cluster_id = int(update["cluster_id"])
        records[cluster_id] = {
            **records.get(cluster_id, {}),
            **update,
        }
    pd.DataFrame(
        [records[key] for key in sorted(records)]
    ).to_csv(report_path, index=False)
    return report_path


def _read_existing_cluster_output(
    output_path,
    layer_name,
    cluster_id,
    raster_crs,
    raster_extent,
    expected_count,
):
    if not output_path.is_file():
        return None
    try:
        existing = gpd.read_file(output_path, layer=layer_name)
    except (OSError, ValueError, RuntimeError):
        return None
    if existing.crs is None or CRS.from_user_input(existing.crs) != raster_crs:
        return None
    if len(existing) != expected_count:
        return None
    if "cluster_id" not in existing.columns:
        return None
    if not existing.empty:
        if set(existing["cluster_id"].dropna().astype(int)) != {cluster_id}:
            return None
        if not existing.geometry.within(raster_extent.buffer(1e-7)).all():
            return None
    return existing


def download_building_footprints(
    bbox_path="output_data/spatial_processing/cluster_bboxes.shp",
    raster_dir="raster_data",
    output_dir="output_data/building_footprints",
    cluster_ids=None,
    overwrite=False,
):
    """
    Query the public USA Structures GeoParquet data and clip it to raster grids.

    All GeoParquet objects in the public product are considered, independent
    of occupancy classification. The current source publishes bbox covering
    values in Parquet row-group statistics. Those statistics are used to skip
    row groups that cannot intersect a raster extent; exact polygon
    intersections and clipping are then performed after reading candidates.

    The query extent is each DSM's full rectangular extent, transformed
    conservatively to the source CRS. This ensures the raster's edge cells are
    covered even when the cluster bounding-box layer is slightly smaller.
    Public reads must honor HTTP byte ranges. If a range is ignored, the
    operation fails rather than downloading a whole national Parquet object.

    Parameters
    ----------
    bbox_path : str or Path
        Cluster bounding-box vector dataset containing a ``cluster`` field.
    raster_dir : str or Path
        Directory containing matching filled DEM and DSM rasters.
    output_dir : str or Path
        Directory for per-cluster GeoPackages and the processing report.
    cluster_ids : iterable of int, optional
        Optional subset for a pilot run. By default all bounding-box clusters
        are examined.
    overwrite : bool, default False
        Requery clusters even when a valid output matching the current source
        inventory and raster grid already exists.

    Returns
    -------
    pandas.DataFrame
        One row per requested cluster, including query status, retrieved
        feature counts, bytes read, output path, and any warnings or errors.
        A failed query is never reported as a successful empty result.
    """
    bbox_path = Path(bbox_path)
    raster_dir = Path(raster_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    clusters = gpd.read_file(bbox_path)
    if clusters.crs is None:
        raise ValueError("Cluster bounding boxes must have a defined CRS")
    if "cluster" not in clusters.columns:
        raise ValueError("Cluster bounding boxes must contain a 'cluster' field")
    if clusters["cluster"].isna().any():
        raise ValueError("Cluster bounding-box IDs cannot be missing")
    clusters = clusters.copy()
    clusters["cluster"] = pd.to_numeric(
        clusters["cluster"],
        errors="raise",
    ).astype(int)
    if clusters["cluster"].duplicated().any():
        raise ValueError("Each cluster ID must have exactly one bounding box")

    available_cluster_ids = set(clusters["cluster"].astype(int))
    requested_cluster_ids = (
        sorted(available_cluster_ids)
        if cluster_ids is None
        else sorted({int(cluster_id) for cluster_id in cluster_ids})
    )
    unknown_cluster_ids = set(requested_cluster_ids) - available_cluster_ids
    if unknown_cluster_ids:
        raise ValueError(
            f"No bounding boxes found for clusters {sorted(unknown_cluster_ids)}"
        )

    session = requests.Session()
    try:
        source_objects = _list_source_parquet_objects(session)
    except (
        OSError,
        ValueError,
        ET.ParseError,
        requests.RequestException,
    ) as exc:
        session.close()
        report_rows = [
            {
                "cluster_id": cluster_id,
                "query_status": "failed",
                "reused": False,
                "source_url": _SOURCE_PRODUCT_URL,
                "output_path": "",
                "error": str(exc),
                **_raster_report_reset(
                    cluster_id,
                    raster_dir,
                    "blocked",
                ),
            }
            for cluster_id in requested_cluster_ids
        ]
        _upsert_cluster_report(output_dir, report_rows)
        return pd.DataFrame(report_rows)

    inventory_hash = _source_inventory_hash(source_objects)
    report_rows = []

    for cluster_id in requested_cluster_ids:
        bbox_row = clusters.loc[clusters["cluster"] == cluster_id].iloc[0]
        output_path = output_dir / f"cluster{cluster_id}_buildings.gpkg"
        layer_name = f"cluster{cluster_id}_buildings"
        try:
            raster = _raster_pair(cluster_id, raster_dir)
        except (OSError, ValueError, rasterio.errors.RasterioError) as exc:
            report_rows.append({
                "cluster_id": cluster_id,
                "query_status": "invalid_raster_pair",
                "output_path": "",
                "error": str(exc),
                **_raster_report_reset(
                    cluster_id,
                    raster_dir,
                    "unavailable",
                ),
            })
            continue
        if raster is None:
            report_rows.append({
                "cluster_id": cluster_id,
                "query_status": "missing_raster_pair",
                "output_path": "",
                "error": "Matching filled DEM and DSM pair was not found",
                **_raster_report_reset(
                    cluster_id,
                    raster_dir,
                    "unavailable",
                ),
            })
            continue

        raster_extent, query_geometry = _cluster_query_geometry(
            raster["bounds"],
            raster["crs"],
        )
        bbox_covers_raster = _cluster_bbox_covers_raster(
            bbox_row,
            clusters.crs,
            raster_extent,
            raster["crs"],
        )
        raster_signature = json.dumps({
            "crs": raster["crs"].to_wkt(),
            "bounds": raster["bounds"],
            "transform": raster["transform"],
            "width": raster["width"],
            "height": raster["height"],
        }, sort_keys=True)

        previous_report_path = _report_path(output_dir)
        cached_report = None
        if previous_report_path.is_file():
            previous_report = pd.read_csv(previous_report_path)
            matching = previous_report.loc[
                previous_report["cluster_id"].astype(int) == cluster_id
            ]
            if not matching.empty:
                cached_report = matching.iloc[-1].to_dict()
        cached_output = None
        expected_feature_count = None
        cache_warning = ""
        if cached_report is not None:
            try:
                expected_feature_count = int(
                    cached_report["building_footprints_retrieved"]
                )
            except (KeyError, TypeError, ValueError):
                cache_warning = (
                    "Cached report has no valid feature count; refreshing output"
                )
        if (
            not overwrite
            and cached_report is not None
            and expected_feature_count is not None
            and cached_report.get("source_inventory_sha256") == inventory_hash
            and cached_report.get("raster_signature") == raster_signature
            and cached_report.get("query_status") in {"success", "no_buildings"}
        ):
            cached_output = _read_existing_cluster_output(
                output_path,
                layer_name,
                cluster_id,
                raster["crs"],
                raster_extent,
                expected_feature_count,
            )
        if cached_output is not None:
            report_rows.append({
                **cached_report,
                "reused": True,
            })
            continue
        if (
            not overwrite
            and cached_report is not None
            and not cache_warning
        ):
            cache_warning = (
                "Cached output did not match the current source or grid; "
                "refreshing output"
            )

        row_groups = []
        candidate_source_objects = []
        parquet_bytes_read = 0
        total_candidate_row_groups = 0
        source_crs = None
        query_bounds = query_geometry.bounds
        try:
            for item in source_objects:
                object_url = _source_object_url(item["key"])
                remote_file = _HTTPRangeFile(object_url, session)
                parquet_file = pq.ParquetFile(remote_file)
                parquet_bytes_read += remote_file.bytes_read
                object_crs = _geo_metadata_crs(parquet_file)
                if source_crs is None:
                    source_crs = object_crs
                    if source_crs != _SOURCE_CRS:
                        raise ValueError(
                            "USA Structures GeoParquet CRS changed from the "
                            "validated EPSG:4326 source CRS"
                        )
                elif source_crs != object_crs:
                    raise ValueError(
                        f"Inconsistent source CRS in {item['key']}"
                    )
                if "geometry" not in parquet_file.schema_arrow.names:
                    raise ValueError(
                        f"GeoParquet object has no geometry column: {item['key']}"
                    )
                if not {"bbox", "geometry"}.issubset(
                    parquet_file.schema_arrow.names
                ):
                    raise ValueError(
                        f"GeoParquet object has no bbox covering column: {item['key']}"
                    )
                for row_group_index in range(parquet_file.metadata.num_row_groups):
                    statistics = _bbox_row_group_statistics(
                        parquet_file.metadata.row_group(row_group_index)
                    )
                    if _row_group_intersects(statistics, query_bounds):
                        row_groups.append(
                            (item, row_group_index, parquet_file, remote_file)
                        )
                        total_candidate_row_groups += 1
                if any(group[0]["key"] == item["key"] for group in row_groups):
                    candidate_source_objects.append(item)

            if source_crs is None:
                raise ValueError("No GeoParquet source CRS was discovered")
            output_frames = []
            intersecting_features = 0
            clipped_non_polygon_features = 0

            for _, row_group_index, parquet_file, remote_file in row_groups:
                bytes_before = remote_file.bytes_read
                frames, intersecting_count, clipped_non_polygon_count = (
                    _read_row_group_features(
                        parquet_file=parquet_file,
                        row_group_index=row_group_index,
                        source_crs=source_crs,
                        query_geometry=query_geometry,
                        target_crs=raster["crs"],
                        target_extent=raster_extent,
                        cluster_id=cluster_id,
                    )
                )
                output_frames.extend(frames)
                intersecting_features += intersecting_count
                clipped_non_polygon_features += clipped_non_polygon_count
                parquet_bytes_read += remote_file.bytes_read - bytes_before

            if output_frames:
                clipped_features = gpd.GeoDataFrame(
                    pd.concat(output_frames, ignore_index=True),
                    geometry="geometry",
                    crs=raster["crs"],
                )
            else:
                clipped_features = gpd.GeoDataFrame(
                    {
                        "cluster_id": pd.Series(dtype="int64"),
                        "geometry": gpd.GeoSeries(
                            [],
                            crs=raster["crs"],
                        ),
                    },
                    geometry="geometry",
                    crs=raster["crs"],
                )

            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".cluster{cluster_id}_",
                suffix=".gpkg",
                dir=output_dir,
            )
            os.close(descriptor)
            temporary_path = Path(temporary_name)
            temporary_path.unlink()
            try:
                clipped_features.to_file(
                    temporary_path,
                    layer=layer_name,
                    driver="GPKG",
                    index=False,
                )
                check = gpd.read_file(temporary_path, layer=layer_name)
                if check.crs is None or CRS.from_user_input(check.crs) != raster["crs"]:
                    raise OSError("Exported GeoPackage CRS validation failed")
                if len(check) != len(clipped_features):
                    raise OSError("Exported GeoPackage feature count validation failed")
                temporary_path.replace(output_path)
            finally:
                if temporary_path.exists():
                    temporary_path.unlink()

            query_status = "success" if len(clipped_features) else "no_buildings"
            warnings = [cache_warning] if cache_warning else []
            if not bbox_covers_raster:
                warnings.append(
                    "Cluster bounding box is smaller than the raster extent; "
                    "the full raster extent was used for querying"
                )
            if clipped_non_polygon_features:
                warnings.append(
                    f"{clipped_non_polygon_features} boundary-only or "
                    "non-polygon intersections were excluded from the footprint layer"
                )
            report_rows.append({
                "cluster_id": cluster_id,
                "query_status": query_status,
                "reused": False,
                "source_url": _SOURCE_PRODUCT_URL,
                "source_inventory_sha256": inventory_hash,
                "source_objects": json.dumps([
                    {
                        "key": item["key"],
                        "etag": item["etag"],
                        "last_modified": item["last_modified"],
                    }
                    for item in candidate_source_objects
                ]),
                "source_crs": source_crs.to_string(),
                "query_bounds_epsg4326": json.dumps(query_geometry.bounds),
                "raster_signature": raster_signature,
                "bbox_covers_raster": bbox_covers_raster,
                "candidate_row_groups": total_candidate_row_groups,
                "source_features_intersecting": intersecting_features,
                "building_footprints_retrieved": len(clipped_features),
                "clipped_non_polygon_features": clipped_non_polygon_features,
                "parquet_bytes_read": parquet_bytes_read,
                "output_path": str(output_path),
                "warnings": "; ".join(warnings),
                "error": "",
                **_raster_report_reset(
                    cluster_id,
                    raster_dir,
                    "pending",
                ),
            })
        except (
            OSError,
            RuntimeError,
            ValueError,
            requests.RequestException,
            pa.ArrowException,
        ) as exc:
            report_rows.append({
                "cluster_id": cluster_id,
                "query_status": "failed",
                "reused": False,
                "source_url": _SOURCE_PRODUCT_URL,
                "source_inventory_sha256": inventory_hash,
                "output_path": "",
                "error": str(exc),
                **_raster_report_reset(
                    cluster_id,
                    raster_dir,
                    "blocked",
                ),
            })

    _upsert_cluster_report(output_dir, report_rows)
    session.close()
    return pd.DataFrame(report_rows)


def _vector_signature(source_path, footprints):
    if source_path is not None:
        stat = source_path.stat()
        identity = f"{source_path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"
        return hashlib.sha256(identity.encode()).hexdigest()

    digest = hashlib.sha256(str(footprints.crs).encode())
    for geometry in footprints.geometry:
        digest.update(b"" if geometry is None else geometry.wkb)
    return digest.hexdigest()


def _read_acquisition_status(report_path, cluster_id):
    if not report_path.is_file():
        return None
    report = pd.read_csv(report_path)
    if "cluster_id" not in report.columns or "query_status" not in report.columns:
        raise ValueError(
            f"Building footprint report has an invalid schema: {report_path}"
        )
    matching = report.loc[report["cluster_id"].astype(int) == cluster_id]
    return None if matching.empty else matching.iloc[-1]["query_status"]


def _load_footprint_source(building_footprints, footprint_dir, cluster_id):
    source_path = None
    if isinstance(building_footprints, gpd.GeoDataFrame):
        footprints = building_footprints.copy()
        source_label = "in-memory GeoDataFrame"
    else:
        if building_footprints is None:
            source_path = footprint_dir / f"cluster{cluster_id}_buildings.gpkg"
        else:
            supplied_path = Path(building_footprints)
            source_path = (
                supplied_path / f"cluster{cluster_id}_buildings.gpkg"
                if supplied_path.is_dir()
                else supplied_path
            )
        if not source_path.is_file():
            return None, None, f"Building footprint source not found: {source_path}"
        footprints = gpd.read_file(source_path)
        source_label = str(source_path)

    if footprints.crs is None:
        raise ValueError("Building footprint data must have a defined CRS")
    if "geometry" not in footprints:
        raise ValueError("Building footprint data has no geometry column")
    return footprints, source_path, source_label


def _clip_footprints_to_grid(footprints, raster_crs, raster_extent):
    if footprints.empty:
        return footprints.to_crs(raster_crs), 0
    projected = footprints.to_crs(raster_crs)
    if projected.geometry.isna().any():
        raise ValueError("Building footprint data contain missing geometries")
    if (~projected.geometry.is_valid).any():
        raise ValueError("Building footprint data contain invalid geometries")

    intersects = projected.geometry.intersects(raster_extent)
    clipped = projected.loc[intersects].copy()
    clipped_count = 0
    kept_rows = []
    kept_geometries = []
    for position, geometry in enumerate(
        clipped.geometry.intersection(raster_extent)
    ):
        polygonal = _as_multipolygon(geometry)
        if polygonal is None or polygonal.is_empty or polygonal.area == 0:
            clipped_count += 1
            continue
        kept_rows.append(position)
        kept_geometries.append(polygonal)
    clipped = clipped.iloc[kept_rows].copy()
    clipped.geometry = gpd.GeoSeries(
        kept_geometries,
        index=clipped.index,
        crs=raster_crs,
    )
    return clipped, clipped_count


def _raster_matches_reference(path, dsm, source_signature, grid_signature, all_touched):
    if not path.is_file():
        return False
    try:
        with rasterio.open(path) as result:
            tags = result.tags()
            return (
                result.crs == dsm.crs
                and result.transform == dsm.transform
                and result.res == dsm.res
                and result.bounds == dsm.bounds
                and (result.width, result.height) == (dsm.width, dsm.height)
                and result.count == 1
                and result.dtypes == ("uint8",)
                and tags.get("SOURCE_SIGNATURE") == source_signature
                and tags.get("DSM_GRID_SIGNATURE") == grid_signature
                and tags.get("ALL_TOUCHED") == str(bool(all_touched))
            )
    except (OSError, rasterio.errors.RasterioError):
        return False


def _grid_signature(dataset):
    signature = {
        "crs": CRS.from_user_input(dataset.crs).to_wkt(),
        "transform": tuple(dataset.transform),
        "bounds": tuple(dataset.bounds),
        "width": dataset.width,
        "height": dataset.height,
    }
    return hashlib.sha256(
        json.dumps(signature, sort_keys=True).encode()
    ).hexdigest()


def _building_raster_statistics(path, dsm_path, cluster_id, all_touched):
    with rasterio.open(path) as result, rasterio.open(dsm_path) as dsm:
        aligned = (
            result.crs == dsm.crs
            and result.transform == dsm.transform
            and result.res == dsm.res
            and result.bounds == dsm.bounds
            and (result.width, result.height) == (dsm.width, dsm.height)
        )
        values = result.read(1)
        dsm_valid = dsm.dataset_mask() != 0
        nodata_count = int(np.count_nonzero(~dsm_valid))
        building_count = int(np.count_nonzero(values == 1))
        non_building_count = int(np.count_nonzero(values == 0))
        valid_count = building_count + non_building_count
        invalid_values = set(np.unique(values)) - {0, 1, 255}
        if invalid_values:
            raise OSError(
                f"Building raster contains invalid class values: {invalid_values}"
            )
        if not aligned:
            raise OSError("Building raster is not aligned with its DSM")
        if int(np.count_nonzero(values == 255)) != nodata_count:
            raise OSError("Building raster NoData mask differs from its DSM")
        return {
            "cluster_id": cluster_id,
            "raster_status": "success",
            "all_touched": bool(all_touched),
            "building_pixel_count": building_count,
            "non_building_pixel_count": non_building_count,
            "nodata_pixel_count": nodata_count,
            "valid_pixel_count": valid_count,
            "building_area_percent": (
                100 * building_count / valid_count if valid_count else np.nan
            ),
            "raster_width": result.width,
            "raster_height": result.height,
            "raster_dtype": result.dtypes[0],
            "raster_nodata_value": result.nodata,
            "raster_crs": result.crs.to_string(),
            "raster_resolution": json.dumps(result.res),
            "raster_bounds": json.dumps(tuple(result.bounds)),
            "grid_alignment_valid": aligned,
            "output_raster_path": str(path),
        }


def rasterize_building_footprints(
    building_footprints=None,
    raster_dir="raster_data",
    footprint_dir="output_data/building_footprints",
    output_dir="raster_data",
    cluster_ids=None,
    all_touched=False,
    overwrite=False,
):
    """
    Rasterize building footprints onto each cluster's existing DSM grid.

    The output uses unsigned 8-bit values: 1 for building and 0 for
    non-building. DSM-invalid cells use 255 as an explicit NoData value so
    they are not mislabeled as non-building. With ``all_touched=False``,
    Rasterio classifies cells primarily by their center; setting it to True
    includes every cell touched by a polygon and can expand building edges.

    Parameters
    ----------
    building_footprints : GeoDataFrame, str or Path, optional
        Local footprint layer, directory of cluster GeoPackages, or an
        in-memory GeoDataFrame. If omitted, use the per-cluster GeoPackages
        produced by :func:`download_building_footprints`.
    raster_dir : str or Path, default "raster_data"
        Directory containing the reference DSM rasters.
    footprint_dir : str or Path, default "output_data/building_footprints"
        Directory containing the downloaded per-cluster GeoPackages.
    output_dir : str or Path, default "raster_data"
        Directory for the binary building rasters.
    cluster_ids : iterable of int, optional
        Optional cluster subset. By default all clusters with a DSM are used.
    all_touched : bool, default False
        Whether to burn pixels touched by polygons rather than primarily
        pixels whose centers fall inside them.
    overwrite : bool, default False
        Rebuild outputs even when their source and DSM grid signatures match.

    Returns
    -------
    pandas.DataFrame
        Per-cluster raster statistics, grid validation, output path, and
        processing warnings or errors.
    """
    raster_dir = Path(raster_dir)
    footprint_dir = Path(footprint_dir)
    output_dir = Path(output_dir)
    footprint_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not isinstance(all_touched, (bool, np.bool_)):
        raise ValueError("all_touched must be a boolean")

    available_clusters = set()
    for dsm_path in raster_dir.glob("cluster*_DSM.tif"):
        prefix, suffix = dsm_path.stem.removeprefix("cluster").split("_", 1)
        if suffix == "DSM" and prefix.lstrip("-").isdigit():
            available_clusters.add(int(prefix))
    requested_clusters = (
        sorted(available_clusters)
        if cluster_ids is None
        else sorted({int(cluster_id) for cluster_id in cluster_ids})
    )

    report_rows = []
    acquisition_report_path = _report_path(footprint_dir)
    for cluster_id in requested_clusters:
        dsm_path = raster_dir / f"cluster{cluster_id}_DSM.tif"
        output_path = output_dir / f"cluster{cluster_id}_buildings.tif"
        if not dsm_path.is_file():
            report_rows.append({
                "cluster_id": cluster_id,
                "raster_status": "missing_dsm",
                "output_raster_path": "",
                "error": f"Reference DSM was not found: {dsm_path}",
                **_raster_report_reset(
                    cluster_id,
                    raster_dir,
                    "missing_dsm",
                ),
            })
            continue

        try:
            if building_footprints is None:
                acquisition_status = _read_acquisition_status(
                    acquisition_report_path,
                    cluster_id,
                )
                if acquisition_status not in {"success", "no_buildings"}:
                    report_rows.append({
                        "cluster_id": cluster_id,
                        "raster_status": "incomplete_footprint_query",
                        "output_raster_path": "",
                        "error": (
                            "No successful footprint query is recorded for "
                            f"cluster {cluster_id}"
                        ),
                        **_raster_report_reset(
                            cluster_id,
                            raster_dir,
                            "incomplete_footprint_query",
                        ),
                    })
                    continue

            footprints, source_path, source_label = _load_footprint_source(
                building_footprints,
                footprint_dir,
                cluster_id,
            )
            if footprints is None:
                report_rows.append({
                    "cluster_id": cluster_id,
                    "raster_status": "missing_footprints",
                    "output_raster_path": "",
                    "error": source_label,
                    **_raster_report_reset(
                        cluster_id,
                        raster_dir,
                        "missing_footprints",
                    ),
                })
                continue

            source_signature = _vector_signature(source_path, footprints)
            with rasterio.open(dsm_path) as dsm:
                if dsm.crs is None:
                    raise ValueError(f"DSM CRS is missing: {dsm_path}")
                grid_signature = _grid_signature(dsm)
                raster_extent = box(*dsm.bounds)
                raster_crs = CRS.from_user_input(dsm.crs)

                if (
                    not overwrite
                    and _raster_matches_reference(
                        output_path,
                        dsm,
                        source_signature,
                        grid_signature,
                        all_touched,
                    )
                ):
                    report_rows.append({
                        **_building_raster_statistics(
                            output_path,
                            dsm_path,
                            cluster_id,
                            all_touched,
                        ),
                        "reused": True,
                        "source_path": source_label,
                        "building_footprint_count": np.nan,
                        "warning": "",
                        "error": "",
                    })
                    continue

                clipped, boundary_only_count = _clip_footprints_to_grid(
                    footprints,
                    raster_crs,
                    raster_extent,
                )
                shapes = [
                    (geometry, 1)
                    for geometry in clipped.geometry
                    if geometry is not None and not geometry.is_empty
                ]
                building_array = rasterize(
                    shapes=shapes,
                    out_shape=(dsm.height, dsm.width),
                    transform=dsm.transform,
                    fill=0,
                    all_touched=bool(all_touched),
                    dtype="uint8",
                )
                valid_mask = dsm.dataset_mask() != 0
                nodata_value = 255 if np.any(~valid_mask) else None
                if nodata_value is not None:
                    building_array[~valid_mask] = nodata_value
                profile = dsm.profile.copy()
                profile.update(
                    driver="GTiff",
                    count=1,
                    dtype="uint8",
                    nodata=nodata_value,
                )

            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".cluster{cluster_id}_buildings_",
                suffix=".tif",
                dir=output_dir,
            )
            os.close(descriptor)
            temporary_path = Path(temporary_name)
            try:
                with rasterio.open(temporary_path, "w", **profile) as output:
                    output.write(building_array, 1)
                    output.update_tags(
                        CLUSTER_ID=str(cluster_id),
                        BUILDING_CLASSES="1=building,0=non-building,255=DSM NoData",
                        SOURCE_SIGNATURE=source_signature,
                        SOURCE_PATH=source_label,
                        DSM_GRID_SIGNATURE=grid_signature,
                        ALL_TOUCHED=str(bool(all_touched)),
                    )
                _building_raster_statistics(
                    temporary_path,
                    dsm_path,
                    cluster_id,
                    all_touched,
                )
                temporary_path.replace(output_path)
            finally:
                if temporary_path.exists():
                    temporary_path.unlink()

            statistics = _building_raster_statistics(
                output_path,
                dsm_path,
                cluster_id,
                all_touched,
            )
            warnings = []
            if boundary_only_count:
                warnings.append(
                    f"{boundary_only_count} boundary-only/non-polygon "
                    "intersections did not contribute building pixels"
                )
            if all_touched:
                warnings.append(
                    "all_touched=True can expand building boundaries"
                )
            report_rows.append({
                **statistics,
                "reused": False,
                "source_path": source_label,
                "building_footprint_count": len(clipped),
                "warning": "; ".join(warnings),
                "error": "",
            })
        except (
            OSError,
            RuntimeError,
            ValueError,
            rasterio.errors.RasterioError,
        ) as exc:
            report_rows.append({
                "cluster_id": cluster_id,
                "raster_status": "failed",
                "output_raster_path": "",
                "error": str(exc),
                **_raster_report_reset(
                    cluster_id,
                    raster_dir,
                    "failed",
                ),
            })

    _upsert_cluster_report(footprint_dir, report_rows)
    return pd.DataFrame(report_rows)
