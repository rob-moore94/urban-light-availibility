
from pathlib import Path

import pandas as pd
import geopandas as gpd
from shapely.geometry import box
from sklearn.cluster import DBSCAN
import math
from pyproj import Transformer

# Read point data function, will identify clusters of data to export
# bounding boxes for each cluster
def create_cluster_bboxes(
    csv_path,
    output_dir="output_data",
    cluster_distance=500,
    buffer=100,
):
    """
    Read CSV points, identify spatial clusters, and export
    buffered bounding boxes as a shapefile.

    Parameters
    ----------
    csv_path : str
        Input CSV containing x and y coordinates in EPSG:4326.
    output_dir : str
        Folder for the output shapefile.
    cluster_distance : float
        Maximum neighbor distance (meters) for DBSCAN clustering.
    buffer : float
        Distance (meters) to expand each cluster bounding box.
    """

    # Read input point data
    df = pd.read_csv(csv_path)

    # Convert coordinates into a GeoDataFrame
    points = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["x"], df["y"]),
        crs="EPSG:4326",
    )

    # Automatically estimate the appropriate UTM CRS
    utm_crs = points.estimate_utm_crs()

    # Reproject points into the estimated UTM zone
    points = points.to_crs(utm_crs)

    print(f"Estimated UTM CRS: {utm_crs}") 

    # Find spatial clusters using projected X and Y coordinates
    coords = [
        (point.x, point.y)
        for point in points.geometry
    ]

    clustering = DBSCAN(
        eps=cluster_distance,
        min_samples=1,
    ).fit(coords)

    points["cluster"] = clustering.labels_

    # Generate one buffered bounding box per cluster
    bboxes = []

    for cluster_id, group in points.groupby("cluster"):

        minx, miny, maxx, maxy = group.total_bounds

        bbox = box(
            minx - buffer,
            miny - buffer,
            maxx + buffer,
            maxy + buffer,
        )

        bboxes.append({
            "cluster": int(cluster_id),
            "n_points": len(group),
            "geometry": bbox,
        })

    # Create bounding-box GeoDataFrame
    bbox_gdf = gpd.GeoDataFrame(
        bboxes,
        crs=utm_crs,
    )

    # Export as shapefile
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "cluster_bboxes.shp"

    bbox_gdf.to_file(output_path)

    print(f"Input points: {len(points)}")
    print(f"Clusters identified: {len(bbox_gdf)}")
    print(f"Shapefile saved: {output_path}")

    return bbox_gdf

# find metadata
def get_usgs_ept_metadata(project, timeout=30):
    """
    Retrieve metadata for a USGS LiDAR EPT project
    hosted in the public AWS S3 bucket.

    Does not download point-cloud data.
    """
    import requests

    url = (
        "https://usgs-lidar-public.s3.us-west-2.amazonaws.com/"
        f"{project}/ept.json"
    )

    response = requests.get(url, timeout=timeout)

    if response.status_code != 200:
        return None

    metadata = response.json()

    # Add project name and URL to metadata
    metadata["project"] = project
    metadata["ept_url"] = url

    return metadata
# List EPT projects in the public USGS AWS bucket
def list_usgs_ept_projects(prefix="MA_"):
    """
    List available USGS LiDAR EPT projects from the public AWS bucket.

    prefix:
        "MA_" = Massachusetts
        "CA_" = California
        "" = All projects
    """

    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config

    # Connect to the public AWS S3 bucket without credentials
    s3 = boto3.client(
        "s3",
        region_name="us-west-2",
        config=Config(signature_version=UNSIGNED)
    )

    projects = []

    # List project folders rather than individual LiDAR files
    paginator = s3.get_paginator("list_objects_v2")

    for page in paginator.paginate(
        Bucket="usgs-lidar-public",
        Prefix=prefix,
        Delimiter="/"
    ):
        for folder in page.get("CommonPrefixes", []):
            projects.append(folder["Prefix"].rstrip("/"))

    return sorted(set(projects))

# Search EPT projects intersecting AOI bounding boxes
def search_ept_projects(
    bbox_path,
    prefix="MA_",
):
    """
    Search the public USGS AWS EPT bucket for projects
    intersecting input AOI bounding boxes.

    prefix:
        "MA_" searches Massachusetts projects.
        "CA_" searches California projects.
        "" searches all projects (much slower).

    Returns a DataFrame with one row per AOI/project match.
    """

    import geopandas as gpd
    import pandas as pd
    from shapely.geometry import box
    from pyproj import CRS

    # Read the bounding-box shapefile
    aois = gpd.read_file(bbox_path)

    if aois.crs is None:
        raise ValueError("AOI shapefile has no CRS")

    # Find project folders using our existing utility
    projects = list_usgs_ept_projects(prefix=prefix)

    print(f"Found {len(projects)} candidate EPT projects")

    rows = []

    for project in projects:

        # Retrieve EPT metadata without downloading points
        try:
            metadata = get_usgs_ept_metadata(project)
        except Exception as exc:
            print(f"Could not read {project}: {exc}")
            continue

        if metadata is None:
            continue

        # EPT bounds contain X,Y,Z minimum and maximum
        bounds = metadata.get(
            "boundsConforming", metadata.get("bounds")
        )

        if bounds is None or len(bounds) != 6:
            print(f"Missing valid bounds: {project}")
            continue

        # Identify the horizontal CRS
        srs = metadata.get("srs", {})

        try:
            if srs.get("horizontal"):
                source_crs = CRS.from_user_input(srs["horizontal"])
            else:
                source_crs = CRS.from_wkt(srs["wkt"])
        except Exception as exc:
            print(f"Could not identify CRS for {project}: {exc}")
            continue

        # Create polygon from dataset bounds
        dataset_bbox = box(
            bounds[0], bounds[1],
            bounds[3], bounds[4]
        )

        # Reproject dataset extent into AOI CRS
        dataset_gdf = gpd.GeoSeries(
            [dataset_bbox], crs=source_crs
        ).to_crs(aois.crs)

        dataset_polygon = dataset_gdf.iloc[0]

        # Compare each AOI against the dataset
        for _, aoi in aois.iterrows():

            intersection = aoi.geometry.intersection(
                dataset_polygon
            )

            if intersection.is_empty:
                continue

            overlap_pct = (
                intersection.area / aoi.geometry.area * 100
            )

            rows.append({
                "cluster": aoi["cluster"],
                "n_points": aoi["n_points"],
                "project": project,
                "overlap_pct": round(overlap_pct, 2),
                "ept_url": metadata["ept_url"],
                "source_crs": source_crs.to_string(),
            })

    report = pd.DataFrame(
        rows,
        columns=[
            "cluster",
            "n_points",
            "project",
            "overlap_pct",
            "ept_url",
            "source_crs",
        ],
    )

    return report

# Select the best EPT project for each AOI cluster

def select_ept_projects(
    report,
    selections,
    output_path=None,
):
    """
    Select one EPT project for each specified AOI cluster.

    Parameters
    ----------
    report : pd.DataFrame
        Output from search_ept_projects().

    selections : dict
        Dictionary mapping cluster IDs to project names.
        Example: {0: "MA_CentralEastern_1_2021"}

    output_path : str or Path, optional
        CSV path for exporting selected projects.

    Returns
    -------
    pd.DataFrame
        Selected EPT datasets, one row per chosen cluster.
    """

    selected_rows = []

    for cluster_id, project_name in selections.items():

        # Find the matching cluster and project
        match = report[
            (report["cluster"] == cluster_id) &
            (report["project"] == project_name)
        ]

        # Make sure the selection exists
        if match.empty:
            raise ValueError(
                f"Project '{project_name}' is not available "
                f"for cluster {cluster_id}"
            )

        selected_rows.append(match.iloc[0])

    # Combine selected records into a new DataFrame
    selected = pd.DataFrame(selected_rows).reset_index(drop=True)

    # Export selections if requested
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        selected.to_csv(output_path, index=False)

        print(f"Selected projects saved: {output_path}")

    return selected


import math
from pathlib import Path
from pyproj import Transformer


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

# Chunk bounding boxes into smaller tiles for processing

def create_raster_chunks(
    bbox_path,
    chunk_size=250,
    resolution=1.0,
):
    """
    Divide AOI bounding boxes into smaller raster chunks.

    Parameters
    ----------
    bbox_path : str or Path
        Path to cluster bounding-box shapefile.

    chunk_size : float
        Maximum chunk width and height in meters.

    resolution : float
        Output raster resolution in meters.

    Returns
    -------
    GeoDataFrame
        Individual raster chunks with cluster IDs.
    """
    import numpy as np
    import geopandas as gpd
    from shapely.geometry import box

    aois = gpd.read_file(bbox_path)

    if aois.crs is None or not aois.crs.is_projected:
        raise ValueError("AOIs must use a projected CRS")

    if chunk_size <= 0 or resolution <= 0:
        raise ValueError("Chunk size and resolution must be positive")

    # Ensure each chunk contains whole raster cells
    chunk_pixels = int(round(chunk_size / resolution))

    if chunk_pixels < 1:
        raise ValueError("Chunk size must be at least one raster cell")

    chunk_size = chunk_pixels * resolution

    chunks = []

    for _, aoi in aois.iterrows():

        minx, miny, maxx, maxy = aoi.geometry.bounds

        # Align the full extent to the raster grid
        minx = np.floor(minx / resolution) * resolution
        miny = np.floor(miny / resolution) * resolution
        maxx = np.ceil(maxx / resolution) * resolution
        maxy = np.ceil(maxy / resolution) * resolution

        chunk_id = 0

        for x in np.arange(minx, maxx, chunk_size):
            for y in np.arange(miny, maxy, chunk_size):

                xmax = min(x + chunk_size, maxx)
                ymax = min(y + chunk_size, maxy)

                chunks.append({
                    "cluster": int(aoi["cluster"]),
                    "chunk_id": chunk_id,
                    "geometry": box(x, y, xmax, ymax),
                })

                chunk_id += 1

    return gpd.GeoDataFrame(
        chunks,
        crs=aois.crs,
    )

import time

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
                    and np.allclose(src.res, (1.0, 1.0))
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
                        resolution=1.0,
                    )
                else:
                    pipeline = create_ept_dsm_pipeline(
                        ept_url, bounds, path,
                        target_crs=target_crs,
                        source_crs=source_crs,
                        resolution=1.0,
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

    for raster_type in ("DEM", "DSM"):

        files = [
            chunk_dir / f"chunk{cid}_{raster_type}.tif"
            for cid in sorted(expected_ids)
        ]

        output_path = (
            output_dir / f"cluster{cluster_id}_{raster_type}.tif"
            if raster_type == "DSM"
            else output_dir / f"cluster{cluster_id}_DEM_raw.tif"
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

    # Confirm the final DEM and DSM share exactly the same grid
    with rasterio.open(paths["DEM"]) as dem, \
         rasterio.open(paths["DSM"]) as dsm:

        if (
            dem.crs != dsm.crs
            or dem.transform != dsm.transform
            or dem.width != dsm.width
            or dem.height != dsm.height
        ):
            raise ValueError("Final DEM and DSM are not aligned")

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

    print(f"Saved filled DEM: {filled_path}")

    return {
        "dem_raw": paths["DEM"],
        "dem_filled": filled_path,
        "dsm": paths["DSM"],
    }
