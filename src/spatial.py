from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box
from sklearn.cluster import DBSCAN


# Read point data function, will identify clusters of data to export
# bounding boxes for each cluster
def create_cluster_bboxes(
    csv_path,
    output_dir="output_data/spatial_processing",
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
