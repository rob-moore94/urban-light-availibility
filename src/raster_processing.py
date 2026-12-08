from copy import deepcopy
import math
from pathlib import Path
import re
import tempfile
import time

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import CRS, Transformer
from rasterio.transform import rowcol
from shapely.geometry import LineString


def create_ept_dem_pipeline(
    ept_url,
    bbox,
    output_tif,
    target_crs="EPSG:32619",
    source_crs="EPSG:3857",
    resolution=1.0,
):
    """
    Build a PDAL pipeline to generate a DEM from cloud-hosted EPT.

    Parameters
    ----------
    ept_url : str
        URL to the cloud EPT dataset's ept.json.

    bbox : list
        [minx, miny, maxx, maxy] in target_crs.

    output_tif : str or Path
        Local output GeoTIFF path.

    target_crs : str
        Projected CRS for DEM output, in meters.

    source_crs : str
        Horizontal CRS of the EPT dataset.

    resolution : float
        Output raster resolution in meters.

    Returns
    -------
    dict
        PDAL pipeline definition.
    """

    # Validate input extent and resolution
    minx, miny, maxx, maxy = map(float, bbox)

    if minx >= maxx or miny >= maxy:
        raise ValueError("Invalid bounding box")

    if resolution <= 0:
        raise ValueError("Resolution must be positive")

    # Snap output bounds to an exact raster grid
    west = math.floor(minx / resolution) * resolution
    south = math.floor(miny / resolution) * resolution
    east = math.ceil(maxx / resolution) * resolution
    north = math.ceil(maxy / resolution) * resolution

    width = int(round((east - west) / resolution))
    height = int(round((north - south) / resolution))

    # Transform the AOI extent to the source CRS for EPT querying
    transformer = Transformer.from_crs(
        target_crs,
        source_crs,
        always_xy=True,
    )

    src_west, src_south, src_east, src_north = (
        transformer.transform_bounds(
            west, south, east, north,
            densify_pts=21,
        )
    )

    reader_bounds = (
        f"([{src_west}, {src_east}], "
        f"[{src_south}, {src_north}])"
    )

    pipeline = {
        "pipeline": [
            {
                "type": "readers.ept",
                "filename": str(ept_url),
                "bounds": reader_bounds,
                "requests": 4,
                "ignore_unreadable": False,
            },
            {
                "type": "filters.reprojection",
                "in_srs": source_crs,
                "out_srs": target_crs,
            },
            {
                "type": "filters.expression",
                "expression": (
                    "Classification == 2"
                ),
            },
            {
                "type": "writers.gdal",
                "filename": str(output_tif),
                "resolution": resolution,
                "origin_x": west,
                "origin_y": south,
                "width": width,
                "height": height,
                "output_type": "idw",
                "dimension": "Z",
                "radius": 2.0,
                "data_type": "float32",
                "nodata": -9999,
                "gdaldriver": "GTiff",
                "gdalopts": (
                    "COMPRESS=LZW,"
                    "TILED=YES,"
                    "BIGTIFF=IF_SAFER"
                ),
            },
        ]
    }

    return pipeline


from copy import deepcopy

def create_ept_dsm_pipeline(
    ept_url,
    bbox,
    output_tif,
    target_crs="EPSG:32619",
    source_crs="EPSG:3857",
    resolution=1.0,
):
    """
    Build a PDAL pipeline to generate a DSM from cloud EPT.

    Uses the same spatial grid as create_ept_dem_pipeline().
    """

    # Reuse the existing DEM pipeline configuration
    pipeline = create_ept_dem_pipeline(
        ept_url=ept_url,
        bbox=bbox,
        output_tif=output_tif,
        target_crs=target_crs,
        source_crs=source_crs,
        resolution=resolution,
    )

    pipeline = deepcopy(pipeline)

    # Keep surface returns, excluding standard noise classes
    pipeline["pipeline"][2]["expression"] = (
        "Classification != 7 && Classification != 18"
    )

    # DSM uses maximum elevation rather than IDW
    writer = pipeline["pipeline"][3]

    writer["output_type"] = "max"
    writer["radius"] = 0.71

    return pipeline

def execute_with_retry(pipeline, run_function, max_attempts=3):
    """
    Retry a PDAL pipeline if execution fails.

    Parameters
    ----------
    pipeline : dict
        PDAL pipeline configuration.

    run_function : callable
        Function that executes the pipeline in a subprocess.

    max_attempts : int
        Maximum number of execution attempts.
    """

    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")

    for attempt in range(1, max_attempts + 1):
        try:
            print(f"Attempt {attempt}/{max_attempts}")

            result = run_function(pipeline)

            print("Pipeline completed successfully")
            return result

        except (RuntimeError, TimeoutError) as exc:
            print(f"Attempt {attempt} failed: {exc}")

            if attempt == max_attempts:
                raise

            time.sleep(3)

def process_ept_cluster(
    chunks,
    selected,
    cluster_id,
    output_dir,
    query_buffer=3.0,
    max_attempts=3,
    resolution=1.0,
):
    """
    Generate DEM/DSM chunks for one cluster using AWS EPT.

    Reads only the selected cloud dataset. Existing validated
    chunks are reused when the function is rerun.

    Does not mosaic or fill NoData.
    """
    import json
    import subprocess
    import tempfile
    import time
    import numpy as np
    import pandas as pd
    import rasterio
    from pyproj import Transformer

    cluster_id = int(cluster_id)
    output_dir = Path(output_dir)
    chunk_dir = output_dir / "chunks" / f"cluster{cluster_id}"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    # Select the EPT project assigned to this cluster
    matches = selected[selected["cluster"] == cluster_id]

    if len(matches) != 1:
        raise ValueError(
            f"Expected one selected EPT project for cluster {cluster_id}"
        )

    project = matches.iloc[0]
    ept_url = str(project["ept_url"])

    # Use the alternate path-style AWS endpoint
    ept_url = ept_url.replace(
        "https://usgs-lidar-public.s3.us-west-2.amazonaws.com/",
        "https://s3-us-west-2.amazonaws.com/usgs-lidar-public/"
    )

    source_crs = str(project["source_crs"])
    target_crs = chunks.crs.to_string()

    cluster_chunks = chunks[
        chunks["cluster"] == cluster_id
    ].sort_values("chunk_id")

    if cluster_chunks.empty:
        raise ValueError(f"No chunks found for cluster {cluster_id}")

    transformer = Transformer.from_crs(
        target_crs, source_crs, always_xy=True
    )

    def validate_raster(path, bounds):
        """Check that a raster matches its intended chunk grid."""
        if not path.exists():
            return False

        try:
            with rasterio.open(path) as src:
                data = src.read(1, masked=True)

                return (
                    src.count == 1
                    and src.crs == chunks.crs
                    and np.allclose(src.res, (resolution, resolution))
                    and np.allclose(
                        tuple(src.bounds), bounds,
                        atol=1e-6, rtol=0
                    )
                    and src.nodata == -9999 
                )
        except Exception:
            return False

    def run_pipeline(pipeline_dict, output_path, bounds):
        """Execute PDAL in a subprocess with limited retries."""

        for attempt in range(1, max_attempts + 1):

            # Remove files left by unsuccessful attempts
            output_path.unlink(missing_ok=True)

            with tempfile.TemporaryDirectory() as temp:
                pipeline_path = Path(temp) / "pipeline.json"
                pipeline_path.write_text(
                    json.dumps(pipeline_dict), encoding="utf-8"
                )

                try:
                    result = subprocess.run(
                        ["pdal", "pipeline", str(pipeline_path)],
                        capture_output=True,
                        text=True,
                        timeout=600,
                    )

                    error = (result.stderr or result.stdout).strip()

                    if result.returncode == 0:
                        if validate_raster(output_path, bounds):
                            return True, attempt, ""

                        error = "Output raster failed validation"

                except subprocess.TimeoutExpired:
                    error = "PDAL execution timed out after 600 seconds"

            print(f"  Attempt {attempt} failed: {error}")

            if attempt < max_attempts:
                time.sleep(3)

        # Never retain incomplete files as valid results
        output_path.unlink(missing_ok=True)
        return False, max_attempts, error

    report = []

    for _, chunk in cluster_chunks.iterrows():

        chunk_id = int(chunk["chunk_id"])
        bounds = tuple(chunk.geometry.bounds)

        print(f"\nCluster {cluster_id}, chunk {chunk_id}")

        paths = {
            "DEM": chunk_dir / f"chunk{chunk_id}_DEM.tif",
            "DSM": chunk_dir / f"chunk{chunk_id}_DSM.tif",
        }

        # Expand source query, but not output raster extent
        xmin, ymin, xmax, ymax = bounds
        buffered = (
            xmin - query_buffer,
            ymin - query_buffer,
            xmax + query_buffer,
            ymax + query_buffer,
        )

        sw, ss, se, sn = transformer.transform_bounds(
            *buffered, densify_pts=21
        )

        reader_bounds = f"([{sw}, {se}], [{ss}, {sn}])"

        for raster_type, path in paths.items():

            if validate_raster(path, bounds):
                print(f"  {raster_type}: already complete")
                success = True
                attempts = 0
                error = ""
            else:
                if raster_type == "DEM":
                    pipeline = create_ept_dem_pipeline(
                        ept_url, bounds, path,
                        target_crs=target_crs,
                        source_crs=source_crs,
                        resolution=resolution,
                    )
                else:
                    pipeline = create_ept_dsm_pipeline(
                        ept_url, bounds, path,
                        target_crs=target_crs,
                        source_crs=source_crs,
                        resolution=resolution,
                    )

                pipeline["pipeline"][0]["bounds"] = reader_bounds

                success, attempts, error = run_pipeline(
                    pipeline, path, bounds
                )

                print(
                    f"  {raster_type}: "
                    f"{'complete' if success else 'FAILED'}"
                )

            report.append({
                "cluster": cluster_id,
                "chunk_id": chunk_id,
                "raster_type": raster_type,
                "success": success,
                "attempts": attempts,
                "path": str(path),
                "error": error,
            })

        # Save progress after each completed chunk
        pd.DataFrame(report).to_csv(
            output_dir / f"cluster{cluster_id}_processing_report.csv",
            index=False,
        )

    return pd.DataFrame(report)

def finalize_ept_cluster(
    chunks,
    report,
    cluster_id,
    output_dir,
    fill_distance=30,
):
    """
    Mosaic completed DEM/DSM chunks and fill DEM NoData.

    Requires every expected chunk to have a successfully
    generated DEM and DSM before producing final outputs.
    """
    import numpy as np
    import rasterio
    from rasterio.merge import merge
    from rasterio.fill import fillnodata
    from contextlib import ExitStack

    cluster_id = int(cluster_id)
    output_dir = Path(output_dir)
    chunk_dir = output_dir / "chunks" / f"cluster{cluster_id}"

    expected = chunks[chunks["cluster"] == cluster_id]
    expected_ids = set(expected["chunk_id"].astype(int))

    # Verify that every required raster is complete
    for raster_type in ("DEM", "DSM"):
        successful = set(
            report.loc[
                (report["cluster"] == cluster_id)
                & (report["raster_type"] == raster_type)
                & (report["success"]),
                "chunk_id",
            ].astype(int)
        )

        missing = expected_ids - successful

        if missing:
            raise RuntimeError(
                f"Cannot mosaic {raster_type}: "
                f"missing chunks {sorted(missing)}"
            )

    paths = {}
    with tempfile.NamedTemporaryFile(
        prefix=f".cluster{cluster_id}_DEM_raw_",
        suffix=".tif",
        dir=output_dir,
        delete=False,
    ) as temporary_file:
        intermediate_dem = Path(temporary_file.name)
    intermediate_dem.unlink()
    paths["DEM"] = intermediate_dem

    for raster_type in ("DEM", "DSM"):

        files = [
            chunk_dir / f"chunk{cid}_{raster_type}.tif"
            for cid in sorted(expected_ids)
        ]

        output_path = (
            output_dir / f"cluster{cluster_id}_DSM.tif"
            if raster_type == "DSM"
            else intermediate_dem
        )

        # Open source rasters, mosaic, and save
        with ExitStack() as stack:
            sources = [
                stack.enter_context(rasterio.open(p))
                for p in files
            ]

            crs = sources[0].crs
            resolution = sources[0].res

            for src in sources:
                if src.crs != crs or src.res != resolution:
                    raise ValueError("Inconsistent chunk CRS/resolution")

            mosaic, transform = merge(
                sources,
                nodata=-9999,
            )

            profile = sources[0].profile.copy()
            profile.update(
                height=mosaic.shape[1],
                width=mosaic.shape[2],
                transform=transform,
                nodata=-9999,
                compress="lzw",
                tiled=True,
            )

            with rasterio.open(output_path, "w", **profile) as dst:
                dst.write(mosaic)

        paths[raster_type] = output_path
        print(f"Saved {raster_type}: {output_path}")

    # Fill DEM gaps using the selected GDAL method
    with rasterio.open(paths["DEM"]) as src:
        dem = src.read(1)
        profile = src.profile.copy()
        valid = np.isfinite(dem) & (dem != src.nodata)

    filled = fillnodata(
        dem.copy(),
        mask=valid.astype("uint8"),
        max_search_distance=fill_distance,
        smoothing_iterations=0,
    )

    # Restore original observed/IDW raster values
    filled[valid] = dem[valid]
    filled[~np.isfinite(filled)] = -9999

    filled_path = output_dir / f"cluster{cluster_id}_DEM_filled.tif"

    with rasterio.open(filled_path, "w", **profile) as dst:
        dst.write(filled.astype("float32"), 1)

    with rasterio.open(filled_path) as dem, \
         rasterio.open(paths["DSM"]) as dsm:
        if (
            dem.crs != dsm.crs
            or dem.transform != dsm.transform
            or dem.width != dsm.width
            or dem.height != dsm.height
            or dem.res != dsm.res
        ):
            raise ValueError("Final DEM and DSM are not aligned")

    intermediate_dem.unlink(missing_ok=True)
    print(f"Saved filled DEM: {filled_path}")

    return {
        "dem_filled": filled_path,
        "dsm": paths["DSM"],
    }


def calculate_light_obstruction_angles(
    points_gdf,
    dem_raster,
    dsm_raster,
    reference_height,
    min_search_distance=3.0,
    max_search_distance=20.0,
    point_id_column=None,
    ray_step_m=1.0,
    north_correction_degrees=0.0,
    export_results=False,
    output_dir="output_data/light_obstruction",
):
    """
    Calculate 360 directional light-obstruction angles for input points.

    The origin of every directional triangle is the input point plus its
    reference height above the DEM ground elevation. The search begins at
    the minimum search distance and ends at the maximum search distance.

    Azimuths use clockwise degrees from projected-grid north:
    north = 0, east = 90, south = 180, and west = 270. An optional north
    correction can rotate projected-grid directions toward geographic north.

    Parameters
    ----------
    points_gdf : geopandas.GeoDataFrame
        Point geometries in a CRS that can be compared with the rasters.
    dem_raster : str, Path, or rasterio DatasetReader
        Ground-elevation raster.
    dsm_raster : str, Path, or rasterio DatasetReader
        Surface-elevation raster.
    reference_height : str or numeric
        Column name containing heights above ground in meters, or one numeric
        height applied to every point.
    min_search_distance : str or numeric, default 3.0
        Column name containing minimum search distances in meters, or one
        numeric distance applied to every point.
    max_search_distance : numeric, default 20.0
        Maximum obstruction search distance in meters.
    point_id_column : str, optional
        Point identifier column. The GeoDataFrame index is used if omitted.
    ray_step_m : float, default 1.0
        Distance between ray samples in meters.
    north_correction_degrees : float, default 0.0
        Clockwise correction from projected-grid north to geographic north.
    export_results : bool, default False
        Export directional and point-summary CSV files and obstruction lines
        as a shapefile. The return value is unchanged when exports are enabled.
    output_dir : str or Path, default "output_data/light_obstruction"
        Directory for optional light-obstruction exports.

    Returns
    -------
    tuple
        A directional GeoDataFrame and a dictionary containing the number of
        input points omitted because neither the DEM nor DSM supplied valid
        coverage at the point origin.

    Notes
    -----
    Valid unobstructed directions have a zero-degree angle and no invented
    obstruction geometry or distance. Directions with no valid raster samples
    have a NaN angle and an ``missing_raster`` status. The weighted mean
    excludes missing angles and gives east and west directions weight 2,
    matching the 45-degree east/west sectors of the preliminary method.
    The line shapefile contains obstruction features only. Its field aliases
    are deliberately shorter than the full field names retained in both CSVs.
    """
    if not isinstance(points_gdf, gpd.GeoDataFrame):
        raise TypeError("points_gdf must be a GeoDataFrame")
    if points_gdf.crs is None:
        raise ValueError("points_gdf must have a CRS")
    if ray_step_m <= 0:
        raise ValueError("ray_step_m must be positive")
    if max_search_distance <= 0:
        raise ValueError("max_search_distance must be positive")
    if point_id_column is not None and point_id_column not in points_gdf.columns:
        raise ValueError(f"Missing point identifier column: {point_id_column}")

    def get_parameter(values, name, default=None):
        if isinstance(values, str):
            if values not in points_gdf.columns:
                raise ValueError(f"Missing {name} column: {values}")
            parameter = pd.to_numeric(points_gdf[values], errors="coerce")
        else:
            if not np.isscalar(values):
                raise TypeError(f"{name} must be a column name or numeric value")
            parameter = pd.Series(
                float(values),
                index=points_gdf.index,
            )
        if parameter.isna().any():
            raise ValueError(f"{name} contains missing or invalid values")
        return parameter

    reference_heights = get_parameter(reference_height, "reference_height")
    minimum_distances = get_parameter(
        min_search_distance,
        "min_search_distance",
    )

    if (minimum_distances < 0).any():
        raise ValueError("Minimum search distance cannot be negative")
    if (minimum_distances >= max_search_distance).any():
        raise ValueError(
            "Minimum search distance must be less than maximum search distance"
        )

    dem_owned = isinstance(dem_raster, (str, Path))
    dsm_owned = isinstance(dsm_raster, (str, Path))

    dem_context = rasterio.open(dem_raster) if dem_owned else None
    dsm_context = rasterio.open(dsm_raster) if dsm_owned else None
    dem_src = dem_context if dem_owned else dem_raster
    dsm_src = dsm_context if dsm_owned else dsm_raster

    try:
        if dem_src.crs is None or dsm_src.crs is None:
            raise ValueError("DEM and DSM rasters must have CRS values")
        if dem_src.crs != dsm_src.crs:
            raise ValueError("DEM and DSM rasters must use the same CRS")
        if dem_src.transform != dsm_src.transform:
            raise ValueError("DEM and DSM rasters must be spatially aligned")
        if dem_src.width != dsm_src.width or dem_src.height != dsm_src.height:
            raise ValueError("DEM and DSM rasters must have matching dimensions")

        dem = dem_src.read(1)
        dsm = dsm_src.read(1)
        transform = dem_src.transform
        output_crs = dem_src.crs

        if dem_src.nodata is not None:
            dem = np.where(dem == dem_src.nodata, np.nan, dem)
        if dsm_src.nodata is not None:
            dsm = np.where(dsm == dsm_src.nodata, np.nan, dsm)

        dem = dem.astype("float64")
        dsm = dsm.astype("float64")
        dem[~np.isfinite(dem)] = np.nan
        dsm[~np.isfinite(dsm)] = np.nan

        points = points_gdf.copy()
        if points.crs != output_crs:
            points = points.to_crs(output_crs)

        records = []
        omitted_point_ids = []

        for position, (index, point_row) in enumerate(points.iterrows()):
            point = point_row.geometry
            if point is None or point.is_empty:
                omitted_point_ids.append(
                    point_row[point_id_column] if point_id_column else index
                )
                continue

            row, col = rowcol(transform, point.x, point.y)
            dem_ground = np.nan
            dsm_ground = np.nan

            if 0 <= row < dem.shape[0] and 0 <= col < dem.shape[1]:
                dem_ground = dem[row, col]
                dsm_ground = dsm[row, col]

            if not np.isfinite(dem_ground) or not np.isfinite(dsm_ground):
                omitted_point_ids.append(
                    point_row[point_id_column] if point_id_column else index
                )
                continue

            reference_height_m = float(reference_heights.iloc[position])
            min_distance_m = float(minimum_distances.iloc[position])
            reference_elevation_m = dem_ground + reference_height_m
            point_id = (
                point_row[point_id_column]
                if point_id_column
                else index
            )

            angles = np.full(360, np.nan, dtype=float)
            distances = np.full(360, np.nan, dtype=float)
            vertical_diffs = np.full(360, np.nan, dtype=float)
            obstacle_dsm = np.full(360, np.nan, dtype=float)
            statuses = ["missing_raster"] * 360
            raster_statuses = ["no_valid_raster"] * 360
            geometries = [None] * 360

            for azimuth in range(360):
                adjusted_azimuth = (
                    azimuth + north_correction_degrees
                ) % 360
                theta_radians = math.radians(adjusted_azimuth)

                max_theta = 0.0
                max_distance = np.nan
                max_vertical_diff = np.nan
                max_dsm = np.nan
                max_x = np.nan
                max_y = np.nan
                found_valid_raster_sample = False
                found_missing_raster_sample = False

                dists = np.arange(
                    min_distance_m,
                    max_search_distance + ray_step_m,
                    ray_step_m,
                )

                for distance in dists:
                    if distance <= 0 or distance > max_search_distance:
                        break

                    x = point.x + distance * math.sin(theta_radians)
                    y = point.y + distance * math.cos(theta_radians)
                    sample_row, sample_col = rowcol(transform, x, y)

                    if (
                        sample_row < 0
                        or sample_row >= dsm.shape[0]
                        or sample_col < 0
                        or sample_col >= dsm.shape[1]
                    ):
                        found_missing_raster_sample = True
                        continue

                    surface_elevation = dsm[sample_row, sample_col]
                    if not np.isfinite(surface_elevation):
                        found_missing_raster_sample = True
                        continue

                    found_valid_raster_sample = True
                    vertical_diff = surface_elevation - reference_elevation_m

                    if vertical_diff > 0:
                        theta = math.degrees(
                            math.atan(vertical_diff / distance)
                        )
                        if theta > max_theta:
                            max_theta = theta
                            max_distance = float(distance)
                            max_vertical_diff = float(vertical_diff)
                            max_dsm = float(surface_elevation)
                            max_x = float(x)
                            max_y = float(y)

                if not found_valid_raster_sample:
                    continue

                if found_missing_raster_sample and max_theta == 0.0:
                    continue

                angles[azimuth] = max_theta
                raster_statuses[azimuth] = (
                    "partial_missing"
                    if found_missing_raster_sample
                    else "complete"
                )

                if max_theta > 0:
                    distances[azimuth] = max_distance
                    vertical_diffs[azimuth] = max_vertical_diff
                    obstacle_dsm[azimuth] = max_dsm
                    statuses[azimuth] = "obstruction"
                    geometries[azimuth] = LineString([
                        (point.x, point.y, reference_elevation_m),
                        (max_x, max_y, max_dsm),
                    ])
                else:
                    statuses[azimuth] = "unobstructed"

            valid_mask = ~np.isnan(angles)
            weights = np.ones(360, dtype=float)
            geographic_azimuths = (
                np.arange(360, dtype=float)
                + north_correction_degrees
            ) % 360
            east_or_west = (
                (geographic_azimuths >= 45)
                & (geographic_azimuths <= 135)
            ) | (
                (geographic_azimuths >= 225)
                & (geographic_azimuths <= 315)
            )
            weights[east_or_west] = 2.0
            weights[~valid_mask] = 0.0

            if weights[valid_mask].sum() > 0:
                w_mean_angle = float(
                    np.sum(angles[valid_mask] * weights[valid_mask])
                    / np.sum(weights[valid_mask])
                )
            else:
                w_mean_angle = np.nan

            for azimuth in range(360):
                records.append({
                    "point_id": point_id,
                    "reference_height_m": reference_height_m,
                    "reference_elevation_m": reference_elevation_m,
                    "min_search_m": min_distance_m,
                    "max_search_m": float(max_search_distance),
                    "directional_azimuth": azimuth,
                    "obstruction_angle_deg": angles[azimuth],
                    "horizontal_obstruction_distance_m": distances[azimuth],
                    "vertical_obstruction_difference_m": vertical_diffs[azimuth],
                    "obstruction_dsm_m": obstacle_dsm[azimuth],
                    "angle_status": statuses[azimuth],
                    "raster_status": raster_statuses[azimuth],
                    "w_mean_ang": w_mean_angle,
                    "geometry": geometries[azimuth],
                })

        result_columns = [
            "point_id",
            "reference_height_m",
            "reference_elevation_m",
            "min_search_m",
            "max_search_m",
            "directional_azimuth",
            "obstruction_angle_deg",
            "horizontal_obstruction_distance_m",
            "vertical_obstruction_difference_m",
            "obstruction_dsm_m",
            "angle_status",
            "raster_status",
            "w_mean_ang",
            "geometry",
        ]
        result = gpd.GeoDataFrame(
            records,
            columns=result_columns,
            geometry="geometry",
            crs=output_crs,
        )
        report = {
            "input_points": len(points_gdf),
            "processed_points": len(points_gdf) - len(omitted_point_ids),
            "omitted_points": len(omitted_point_ids),
            "omitted_point_ids": omitted_point_ids,
        }

        if export_results:
            _export_light_obstruction_results(result, output_dir)

        return result, report
    finally:
        if dem_context is not None:
            dem_context.close()
        if dsm_context is not None:
            dsm_context.close()


def _export_light_obstruction_results(results, output_dir):
    """Write directional CSV, point summary CSV, and obstruction-line shapefile."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results.to_csv(output_dir / "directional_angles.csv", index=False)

    summary_columns = [
        column
        for column in (
            "point_id",
            "source_point_row",
            "cluster_id",
            "reference_height_m",
            "reference_elevation_m",
            "min_search_m",
            "max_search_m",
            "w_mean_ang",
        )
        if column in results.columns
    ]
    summary_keys = [
        column
        for column in ("cluster_id", "source_point_row", "point_id")
        if column in results.columns
    ]
    point_summary = results[summary_columns].drop_duplicates(
        subset=summary_keys
    )
    point_summary.to_csv(output_dir / "point_summary.csv", index=False)

    field_aliases = {
        "point_id": "point_id",
        "source_point_row": "src_row",
        "cluster_id": "cluster",
        "reference_height_m": "ref_ht_m",
        "reference_elevation_m": "ref_elev",
        "min_search_m": "min_dist",
        "max_search_m": "max_dist",
        "directional_azimuth": "azimuth",
        "obstruction_angle_deg": "angle_deg",
        "horizontal_obstruction_distance_m": "dist_m",
        "vertical_obstruction_difference_m": "vdiff_m",
        "obstruction_dsm_m": "dsm_m",
        "angle_status": "status",
        "raster_status": "ras_stat",
        "w_mean_ang": "w_mean",
    }

    lines = results.loc[
        results["geometry"].notna()
        & (results["angle_status"] == "obstruction")
    ].copy()
    line_fields = [
        name for name in field_aliases if name in lines.columns
    ]
    lines = lines[line_fields + ["geometry"]].rename(
        columns=field_aliases
    )
    lines.to_file(
        output_dir / "obstruction_lines.shp",
        driver="ESRI Shapefile",
        index=False,
    )


def classify_obstruction_types(
    directional_angles,
    obstruction_lines,
    raster_dir="raster_data",
    export_results=False,
    output_dir="output_data/light_obstruction",
    output_format="parquet",
    overwrite=False,
):
    """
    Classify the maximum obstruction recorded for each direction.

    Positive obstruction directions are joined to the existing obstruction
    line layer using point, source-row, cluster, and azimuth identifiers. The
    line endpoint is the same ray-sampling coordinate used to read the DSM.
    That endpoint is transformed to the aligned building raster CRS and
    sampled without recalculating any obstruction angles.

    Directions marked ``unobstructed`` with complete DSM coverage are
    classified as ``none``. Incomplete obstruction coverage, missing line
    geometry, absent or invalid building rasters, and building-raster NoData
    are classified as ``unknown``. Building values 1 and 0 mean ``building``
    and ``non_building``, respectively.

    Parameters
    ----------
    directional_angles : pandas.DataFrame
        Full directional table returned by the cluster obstruction workflow.
        It must contain point, source-row, cluster, azimuth, angle, and status
        columns. Existing columns and rows are retained.
    obstruction_lines : geopandas.GeoDataFrame
        Existing obstruction-only line layer. Its geometry must have a
        defined CRS, and it must contain ``point_id``, ``src_row``,
        ``cluster``, and ``azimuth`` fields.
    raster_dir : str or Path, default "raster_data"
        Directory containing cluster DSM and building classification rasters.
    export_results : bool, default False
        Export classified directional records when true.
    output_dir : str or Path, default "output_data/light_obstruction"
        Directory for optional classified table exports.
    output_format : {"csv", "parquet", "both"}, default "parquet"
        Format(s) used when exports are enabled.
    overwrite : bool, default False
        Allow replacement of existing classified files.

    Returns
    -------
    tuple
        A DataFrame containing all original directional records plus
        ``obstruction_type`` and ``obstruction_type_status``, and a report
        containing class counts, unknown reasons, raster issues, and paths.

    Raises
    ------
    TypeError
        If the input directional table or line layer has the wrong type.
    ValueError
        If required columns or unique join keys are invalid.
    FileExistsError
        If export targets exist and ``overwrite`` is false.
    """
    if not isinstance(directional_angles, pd.DataFrame):
        raise TypeError("directional_angles must be a pandas DataFrame")
    if not isinstance(obstruction_lines, gpd.GeoDataFrame):
        raise TypeError("obstruction_lines must be a GeoDataFrame")
    if obstruction_lines.crs is None:
        raise ValueError("obstruction_lines must have a defined CRS")
    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be a boolean")
    if output_format not in {"csv", "parquet", "both"}:
        raise ValueError("output_format must be 'csv', 'parquet', or 'both'")

    directional_required = {
        "point_id",
        "source_point_row",
        "cluster_id",
        "directional_azimuth",
        "obstruction_angle_deg",
        "angle_status",
        "raster_status",
    }
    missing_columns = directional_required - set(directional_angles.columns)
    if missing_columns:
        raise ValueError(
            "directional_angles is missing required columns: "
            f"{sorted(missing_columns)}"
        )
    line_required = {"point_id", "src_row", "cluster", "azimuth"}
    missing_line_columns = line_required - set(obstruction_lines.columns)
    if missing_line_columns:
        raise ValueError(
            "obstruction_lines is missing required fields: "
            f"{sorted(missing_line_columns)}"
        )
    if directional_angles["point_id"].isna().any():
        raise ValueError("Directional point identifiers cannot be missing")
    if obstruction_lines["point_id"].isna().any():
        raise ValueError("Obstruction-line point identifiers cannot be missing")

    def integer_values(values, name, minimum=None, maximum=None):
        numeric = pd.to_numeric(values, errors="coerce")
        if numeric.isna().any() or (numeric % 1 != 0).any():
            raise ValueError(f"{name} values must be finite integers")
        if minimum is not None and (numeric < minimum).any():
            raise ValueError(f"{name} values must be at least {minimum}")
        if maximum is not None and (numeric > maximum).any():
            raise ValueError(f"{name} values must be no greater than {maximum}")
        return numeric.astype("int64")

    classified = directional_angles.copy()
    classified["source_point_row"] = integer_values(
        classified["source_point_row"],
        "source_point_row",
        minimum=0,
    )
    classified["cluster_id"] = integer_values(
        classified["cluster_id"],
        "cluster_id",
        minimum=0,
    )
    classified["directional_azimuth"] = integer_values(
        classified["directional_azimuth"],
        "directional_azimuth",
        minimum=0,
        maximum=359,
    )
    direction_keys = [
        "point_id",
        "source_point_row",
        "cluster_id",
        "directional_azimuth",
    ]
    if classified.duplicated(direction_keys).any():
        raise ValueError("Directional point/cluster/azimuth keys must be unique")

    line_table = pd.DataFrame({
        "point_id": obstruction_lines["point_id"].astype(str).to_numpy(),
        "source_point_row": integer_values(
            obstruction_lines["src_row"],
            "obstruction-line source row",
            minimum=0,
        ).to_numpy(),
        "cluster_id": integer_values(
            obstruction_lines["cluster"],
            "obstruction-line cluster",
            minimum=0,
        ).to_numpy(),
        "directional_azimuth": integer_values(
            obstruction_lines["azimuth"],
            "obstruction-line azimuth",
            minimum=0,
            maximum=359,
        ).to_numpy(),
        "obstruction_line": list(obstruction_lines.geometry),
    })
    if line_table.duplicated(direction_keys).any():
        raise ValueError("Obstruction-line join keys must be unique")

    classified["point_id"] = classified["point_id"].astype(str)
    classified = classified.merge(
        line_table,
        how="left",
        on=direction_keys,
        validate="one_to_one",
        sort=False,
    )
    angle_values = pd.to_numeric(
        classified["obstruction_angle_deg"],
        errors="coerce",
    ).to_numpy(dtype="float64")
    angle_status = classified["angle_status"].astype(str).to_numpy()
    raster_status = classified["raster_status"].astype(str).to_numpy()
    classified["obstruction_type"] = "unknown"
    classified["obstruction_type_status"] = "invalid_obstruction_angle"

    complete_unobstructed = (
        (angle_status == "unobstructed")
        & (raster_status == "complete")
        & np.isfinite(angle_values)
        & (angle_values == 0)
    )
    classified.loc[complete_unobstructed, "obstruction_type"] = "none"
    classified.loc[
        complete_unobstructed,
        "obstruction_type_status",
    ] = "valid_unobstructed_direction"

    classified.loc[
        raster_status == "partial_missing",
        "obstruction_type_status",
    ] = "incomplete_obstruction_coverage"
    classified.loc[
        raster_status != "complete",
        "obstruction_type_status",
    ] = np.where(
        raster_status[raster_status != "complete"] == "partial_missing",
        "incomplete_obstruction_coverage",
        "missing_obstruction_coverage",
    )

    positive_obstruction = (
        (angle_status == "obstruction")
        & (raster_status == "complete")
        & np.isfinite(angle_values)
        & (angle_values > 0)
    )
    classified.loc[
        positive_obstruction,
        "obstruction_type_status",
    ] = "awaiting_building_sample"

    raster_dir = Path(raster_dir)
    raster_issues = []
    sample_indexes = np.flatnonzero(positive_obstruction)
    if len(sample_indexes):
        for cluster_id in sorted(
            classified.loc[sample_indexes, "cluster_id"].unique()
        ):
            cluster_indexes = sample_indexes[
                classified.loc[sample_indexes, "cluster_id"].to_numpy()
                == cluster_id
            ]
            dsm_path = raster_dir / f"cluster{cluster_id}_DSM.tif"
            building_path = raster_dir / f"cluster{cluster_id}_buildings.tif"
            if not dsm_path.is_file() or not building_path.is_file():
                missing = [
                    str(path)
                    for path in (dsm_path, building_path)
                    if not path.is_file()
                ]
                classified.loc[
                    cluster_indexes,
                    "obstruction_type_status",
                ] = "missing_building_raster"
                raster_issues.append({
                    "cluster_id": int(cluster_id),
                    "issue": "missing_raster",
                    "paths": missing,
                })
                continue

            try:
                with (
                    rasterio.open(dsm_path) as dsm,
                    rasterio.open(building_path) as buildings,
                ):
                    if dsm.crs is None or buildings.crs is None:
                        raise ValueError("DSM or building raster CRS is missing")
                    if (
                        dsm.crs != buildings.crs
                        or dsm.transform != buildings.transform
                        or dsm.res != buildings.res
                        or dsm.bounds != buildings.bounds
                        or (dsm.width, dsm.height)
                        != (buildings.width, buildings.height)
                    ):
                        raise ValueError(
                            "Building raster is not aligned with its DSM"
                        )
                    if (
                        buildings.count != 1
                        or np.dtype(buildings.dtypes[0]) != np.dtype("uint8")
                        or buildings.nodata != 255
                    ):
                        raise ValueError(
                            "Building raster must be single-band uint8 "
                            "with NoData 255"
                        )

                    line_geometries = classified.loc[
                        cluster_indexes,
                        "obstruction_line",
                    ]
                    valid_line_mask = np.asarray([
                        isinstance(line_geometry, LineString)
                        and not line_geometry.is_empty
                        and len(line_geometry.coords) >= 2
                        for line_geometry in line_geometries
                    ])
                    line_indexes = line_geometries.index.to_numpy()
                    classified.loc[
                        line_indexes[~valid_line_mask],
                        "obstruction_type_status",
                    ] = "missing_obstruction_line"
                    valid_line_indexes = line_indexes[valid_line_mask]

                    if len(valid_line_indexes) == 0:
                        continue

                    endpoint_coordinates = np.asarray([
                        line_geometry.coords[-1][:2]
                        for line_geometry, is_valid in zip(
                            line_geometries,
                            valid_line_mask,
                        )
                        if is_valid
                    ])
                    transformer = Transformer.from_crs(
                        obstruction_lines.crs,
                        buildings.crs,
                        always_xy=True,
                    )
                    endpoint_x, endpoint_y = transformer.transform(
                        endpoint_coordinates[:, 0],
                        endpoint_coordinates[:, 1],
                    )
                    rows, columns = rowcol(
                        buildings.transform,
                        endpoint_x,
                        endpoint_y,
                    )
                    rows = np.asarray(rows, dtype="int64")
                    columns = np.asarray(columns, dtype="int64")
                    in_bounds = (
                        (rows >= 0)
                        & (rows < buildings.height)
                        & (columns >= 0)
                        & (columns < buildings.width)
                    )
                    class_values = np.full(
                        len(valid_line_indexes),
                        255,
                        dtype="uint8",
                    )
                    if in_bounds.any():
                        building_data = buildings.read(1)
                        class_values[in_bounds] = building_data[
                            rows[in_bounds],
                            columns[in_bounds],
                        ]
                    classified.loc[
                        valid_line_indexes[~in_bounds],
                        "obstruction_type_status",
                    ] = "obstruction_endpoint_outside_raster"
                    for class_value, obstruction_type, status in (
                        (0, "non_building", "classified_non_building"),
                        (1, "building", "classified_building"),
                    ):
                        selected_indexes = valid_line_indexes[
                            in_bounds & (class_values == class_value)
                        ]
                        classified.loc[
                            selected_indexes,
                            "obstruction_type",
                        ] = obstruction_type
                        classified.loc[
                            selected_indexes,
                            "obstruction_type_status",
                        ] = status
                    nodata_indexes = valid_line_indexes[
                        in_bounds & (class_values == 255)
                    ]
                    classified.loc[
                        nodata_indexes,
                        "obstruction_type_status",
                    ] = "building_raster_nodata"
                    invalid_indexes = valid_line_indexes[
                        in_bounds & ~np.isin(class_values, [0, 1, 255])
                    ]
                    classified.loc[
                        invalid_indexes,
                        "obstruction_type_status",
                    ] = "invalid_building_class"
            except (OSError, rasterio.errors.RasterioError, ValueError) as exc:
                classified.loc[
                    cluster_indexes,
                    "obstruction_type_status",
                ] = "invalid_building_raster"
                raster_issues.append({
                    "cluster_id": int(cluster_id),
                    "issue": "invalid_raster",
                    "error": str(exc),
                })

    classified = classified.drop(columns=["obstruction_line"])
    class_counts = {
        value: int(classified["obstruction_type"].eq(value).sum())
        for value in ("building", "non_building", "none", "unknown")
    }
    unknown_reasons = (
        classified.loc[
            classified["obstruction_type"] == "unknown",
            "obstruction_type_status",
        ]
        .value_counts()
        .astype(int)
        .to_dict()
    )
    report = {
        "input_directional_records": len(directional_angles),
        "classified_directional_records": len(classified),
        "classification_counts": class_counts,
        "unknown_reasons": unknown_reasons,
        "raster_issues": raster_issues,
        "exported_paths": [],
    }

    if export_results:
        formats = (
            ["csv", "parquet"]
            if output_format == "both"
            else [output_format]
        )
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_paths = [
            output_dir / f"classified_obstruction_angles.{extension}"
            for extension in formats
        ]
        existing_paths = [path for path in output_paths if path.exists()]
        if existing_paths and not overwrite:
            raise FileExistsError(
                "Classified obstruction output exists: "
                + ", ".join(str(path) for path in existing_paths)
            )
        for path in output_paths:
            if path.suffix == ".csv":
                classified.to_csv(path, index=False)
            else:
                classified.to_parquet(path, index=False)
        report["exported_paths"] = [str(path) for path in output_paths]

    return classified, report


def calculate_light_obstruction_angles_by_cluster(
    points_gdf,
    reference_height,
    raster_dir="raster_data",
    min_search_distance=3.0,
    max_search_distance=20.0,
    point_id_column=None,
    ray_step_m=1.0,
    north_correction_degrees=0.0,
    export_results=False,
    output_dir="output_data/light_obstruction",
    cluster_column=None,
):
    """
    Calculate light-obstruction results for points covered by raster clusters.

    Filled DEM files named ``cluster<ID>_DEM_filled.tif`` (or the documented
    compact spelling ``cluster<ID>_DEMfilled.tif``) are paired only with
    ``cluster<ID>_DSM.tif``. Raw DEMs are never used as substitutes.

    Existing cluster assignments are used when ``cluster_column`` is given or
    when the input has a ``cluster`` column. Otherwise, a point is assigned
    only when exactly one valid raster pair fully contains its maximum-search
    distance envelope. Points without suitable LiDAR coverage are omitted and
    included in the returned report.

    Distances are evaluated in each raster's projected CRS. A single
    ``north_correction_degrees`` value is applied to all clusters; no
    per-cluster grid-convergence correction is inferred.

    Parameters
    ----------
    points_gdf : geopandas.GeoDataFrame
        Input point features with a defined CRS.
    reference_height : str or numeric
        Height above ground in meters, as a column name or universal value.
    raster_dir : str or Path, default "raster_data"
        Directory containing cluster DEM and DSM GeoTIFFs.
    min_search_distance : str or numeric, default 3.0
        Minimum search distance in meters, as a column name or universal
        value.
    max_search_distance : float, default 20.0
        Maximum search distance in meters.
    point_id_column : str, optional
        Column containing stable input point identifiers.
    ray_step_m : float, default 1.0
        Distance between ray samples in meters.
    north_correction_degrees : float, default 0.0
        Clockwise correction applied uniformly to all clusters.
    export_results : bool, default False
        Export combined results when true.
    output_dir : str or Path, default "output_data/light_obstruction"
        Directory for combined outputs.
    cluster_column : str, optional
        Existing raster-cluster assignment column. If omitted, a ``cluster``
        column is used automatically when present.

    Returns
    -------
    tuple
        Combined directional GeoDataFrame in the input CRS and a report
        containing omissions, raster-pair problems, and direction data gaps.
    """
    if not isinstance(points_gdf, gpd.GeoDataFrame):
        raise TypeError("points_gdf must be a GeoDataFrame")
    if points_gdf.crs is None:
        raise ValueError("points_gdf must have a CRS")
    if point_id_column is not None and point_id_column not in points_gdf.columns:
        raise ValueError(f"Missing point identifier column: {point_id_column}")
    if cluster_column is not None and cluster_column not in points_gdf.columns:
        raise ValueError(f"Missing cluster column: {cluster_column}")
    if max_search_distance <= 0 or ray_step_m <= 0:
        raise ValueError("Search distance and ray step must be positive")

    if cluster_column is None:
        cluster_column = next(
            (
                column
                for column in ("cluster", "cluster_id")
                if column in points_gdf.columns
            ),
            None,
        )

    raster_dir = Path(raster_dir)
    if not raster_dir.is_dir():
        raise FileNotFoundError(f"Raster directory does not exist: {raster_dir}")

    filled_dems = {}
    raw_dems = {}
    dsms = {}
    for path in raster_dir.glob("cluster*"):
        if not path.is_file() or path.suffix.lower() != ".tif":
            continue
        dem_match = re.fullmatch(
            r"cluster(\d+)_DEM(?:_)?filled\.tif",
            path.name,
            flags=re.IGNORECASE,
        )
        raw_match = re.fullmatch(
            r"cluster(\d+)_DEM(?:_raw)?\.tif",
            path.name,
            flags=re.IGNORECASE,
        )
        dsm_match = re.fullmatch(
            r"cluster(\d+)_DSM\.tif",
            path.name,
            flags=re.IGNORECASE,
        )
        if dem_match:
            filled_dems.setdefault(int(dem_match.group(1)), []).append(path)
        elif raw_match:
            raw_dems.setdefault(int(raw_match.group(1)), []).append(path)
        elif dsm_match:
            dsms.setdefault(int(dsm_match.group(1)), []).append(path)

    cluster_ids = sorted(set(filled_dems) | set(raw_dems) | set(dsms))
    missing_pairs = []
    invalid_pairs = []
    raster_pairs = {}
    pair_metadata = {}

    for cluster_id in cluster_ids:
        dem_candidates = filled_dems.get(cluster_id, [])
        dsm_candidates = dsms.get(cluster_id, [])
        if len(dem_candidates) != 1 or len(dsm_candidates) != 1:
            missing_pairs.append({
                "cluster_id": cluster_id,
                "filled_dem_candidates": [str(p) for p in dem_candidates],
                "dsm_candidates": [str(p) for p in dsm_candidates],
                "raw_dem_present": bool(raw_dems.get(cluster_id)),
            })
            continue

        dem_path = dem_candidates[0]
        dsm_path = dsm_candidates[0]
        try:
            with rasterio.open(dem_path) as dem, rasterio.open(dsm_path) as dsm:
                if dem.crs is None or dsm.crs is None:
                    raise ValueError("Raster CRS is missing")
                if dem.crs != dsm.crs:
                    raise ValueError("DEM and DSM CRS differ")
                if dem.transform != dsm.transform:
                    raise ValueError("DEM and DSM pixel alignment differs")
                if (dem.width, dem.height) != (dsm.width, dsm.height):
                    raise ValueError("DEM and DSM dimensions differ")
                if dem.res != dsm.res:
                    raise ValueError("DEM and DSM resolution differs")
                if not dem.crs.is_projected:
                    raise ValueError("Raster CRS must be projected")
                if CRS.from_user_input(dem.crs).axis_info[0].unit_conversion_factor != 1:
                    raise ValueError("Raster CRS horizontal units must be meters")

                raster_pairs[cluster_id] = (dem_path, dsm_path)
                pair_metadata[cluster_id] = {
                    "crs": dem.crs,
                    "bounds": dem.bounds,
                }
        except (OSError, rasterio.errors.RasterioError, ValueError) as exc:
            invalid_pairs.append({
                "cluster_id": cluster_id,
                "dem_path": str(dem_path),
                "dsm_path": str(dsm_path),
                "error": str(exc),
            })

    issues = []
    assigned = {}
    for row_number, (_, point_row) in enumerate(points_gdf.iterrows()):
        point_id = (
            point_row[point_id_column]
            if point_id_column
            else point_row.name
        )
        point = point_row.geometry
        if point is None or point.is_empty or point.geom_type != "Point":
            issues.append({
                "type": "invalid_point_geometry",
                "point_id": point_id,
                "message": "Input geometry is empty or not a Point",
            })
            continue

        if (
            cluster_column is not None
            and pd.notna(point_row[cluster_column])
        ):
            try:
                cluster_value = float(point_row[cluster_column])
                if not cluster_value.is_integer():
                    raise ValueError
                cluster_id = int(cluster_value)
            except (TypeError, ValueError):
                issues.append({
                    "type": "invalid_cluster_assignment",
                    "point_id": point_id,
                    "message": f"Invalid {cluster_column} value",
                })
                continue
            if cluster_id not in raster_pairs:
                issues.append({
                    "type": "missing_cluster_raster_pair",
                    "point_id": point_id,
                    "cluster_id": cluster_id,
                    "message": "No valid filled DEM/DSM pair for assigned cluster",
                })
                continue
            candidate_ids = [cluster_id]
        else:
            candidate_ids = []
            containing_ids = []
            for cluster_id, metadata in pair_metadata.items():
                transformer = Transformer.from_crs(
                    points_gdf.crs,
                    metadata["crs"],
                    always_xy=True,
                )
                x, y = transformer.transform(point.x, point.y)
                bounds = metadata["bounds"]
                if bounds.left <= x <= bounds.right and bounds.bottom <= y <= bounds.top:
                    containing_ids.append(cluster_id)
                if (
                    bounds.left + max_search_distance <= x
                    and x <= bounds.right - max_search_distance
                    and bounds.bottom + max_search_distance <= y
                    and y <= bounds.top - max_search_distance
                ):
                    candidate_ids.append(cluster_id)

            if len(candidate_ids) > 1:
                issues.append({
                    "type": "ambiguous_raster_cluster",
                    "point_id": point_id,
                    "cluster_ids": candidate_ids,
                    "message": "Point has sufficient coverage in multiple raster clusters",
                })
                continue
            if not candidate_ids:
                issues.append({
                    "type": (
                        "insufficient_raster_coverage"
                        if containing_ids
                        else "no_raster_coverage"
                    ),
                    "point_id": point_id,
                    "cluster_ids": containing_ids,
                    "message": (
                        "No single raster extent covers the full maximum-search envelope"
                        if containing_ids
                        else "Point is outside available raster extents"
                    ),
                })
                continue

        cluster_id = candidate_ids[0]
        metadata = pair_metadata[cluster_id]
        transformer = Transformer.from_crs(
            points_gdf.crs,
            metadata["crs"],
            always_xy=True,
        )
        x, y = transformer.transform(point.x, point.y)
        bounds = metadata["bounds"]
        if not (
            bounds.left + max_search_distance <= x
            and x <= bounds.right - max_search_distance
            and bounds.bottom + max_search_distance <= y
            and y <= bounds.top - max_search_distance
        ):
            issues.append({
                "type": "insufficient_raster_coverage",
                "point_id": point_id,
                "cluster_id": cluster_id,
                "message": "Raster extent does not cover the full maximum-search envelope",
            })
            continue
        assigned.setdefault(cluster_id, []).append(row_number)

    results = []
    omitted_origin_points = []
    directional_data_gaps = []
    source_point_ids = {
        row_number: (
            points_gdf.iloc[row_number][point_id_column]
            if point_id_column
            else points_gdf.index[row_number]
        )
        for row_number in range(len(points_gdf))
    }

    for cluster_id, row_numbers in assigned.items():
        cluster_points = points_gdf.iloc[row_numbers].copy()
        cluster_points["__source_point_row"] = row_numbers
        dem_path, dsm_path = raster_pairs[cluster_id]
        cluster_results, cluster_report = calculate_light_obstruction_angles(
            points_gdf=cluster_points,
            dem_raster=dem_path,
            dsm_raster=dsm_path,
            reference_height=reference_height,
            min_search_distance=min_search_distance,
            max_search_distance=max_search_distance,
            point_id_column="__source_point_row",
            ray_step_m=ray_step_m,
            north_correction_degrees=north_correction_degrees,
        )

        omitted_origin_points.extend(
            cluster_report["omitted_point_ids"]
        )
        if not cluster_results.empty:
            cluster_results["source_point_row"] = cluster_results["point_id"].astype(int)
            cluster_results["point_id"] = cluster_results["source_point_row"].map(
                source_point_ids
            )
            cluster_results["cluster_id"] = cluster_id
            missing_rows = cluster_results.loc[
                cluster_results["raster_status"] != "complete"
            ]
            for source_row, direction_rows in missing_rows.groupby(
                "source_point_row"
            ):
                directional_data_gaps.append({
                    "point_id": source_point_ids[int(source_row)],
                    "cluster_id": cluster_id,
                    "non_complete_direction_count": len(direction_rows),
                    "missing_direction_count": int(
                        (direction_rows["angle_status"] == "missing_raster").sum()
                    ),
                })
            cluster_results = cluster_results.to_crs(points_gdf.crs)
            results.append(cluster_results)

    if results:
        combined = gpd.GeoDataFrame(
            pd.concat(results, ignore_index=True),
            geometry="geometry",
            crs=points_gdf.crs,
        )
    else:
        combined = gpd.GeoDataFrame(
            columns=[
                "point_id",
                "source_point_row",
                "cluster_id",
                "reference_height_m",
                "reference_elevation_m",
                "min_search_m",
                "max_search_m",
                "directional_azimuth",
                "obstruction_angle_deg",
                "horizontal_obstruction_distance_m",
                "vertical_obstruction_difference_m",
                "obstruction_dsm_m",
                "angle_status",
                "raster_status",
                "w_mean_ang",
                "geometry",
            ],
            geometry="geometry",
            crs=points_gdf.crs,
        )

    processed_point_rows = (
        set(combined["source_point_row"].astype(int))
        if not combined.empty
        else set()
    )
    omitted_point_rows = set(range(len(points_gdf))) - processed_point_rows
    omitted_point_ids = [
        source_point_ids[row_number]
        for row_number in sorted(omitted_point_rows)
    ]
    report = {
        "input_points": len(points_gdf),
        "processed_points": len(processed_point_rows),
        "omitted_points": len(omitted_point_rows),
        "omitted_point_ids": omitted_point_ids,
        "omitted_point_rows": sorted(omitted_point_rows),
        "points_missing_origin_data": [
            source_point_ids[int(row_number)]
            for row_number in omitted_origin_points
        ],
        "missing_raster_pairs": missing_pairs,
        "invalid_raster_pairs": invalid_pairs,
        "issues": issues,
        "directional_data_gaps": directional_data_gaps,
    }

    if export_results:
        _export_light_obstruction_results(combined, output_dir)

    return combined, report
