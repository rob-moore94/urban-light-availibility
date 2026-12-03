from pathlib import Path

import pandas as pd


# Find metadata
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
