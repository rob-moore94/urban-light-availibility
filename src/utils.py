"""Compatibility exports for the reorganized src modules."""

from .building_footprints import (
    download_building_footprints,
    rasterize_building_footprints,
)
from .lidar_discovery import (
    get_usgs_ept_metadata,
    list_usgs_ept_projects,
    search_ept_projects,
    select_ept_projects,
)
from .raster_processing import (
    calculate_light_obstruction_angles,
    calculate_light_obstruction_angles_by_cluster,
    create_ept_dem_pipeline,
    create_ept_dsm_pipeline,
    execute_with_retry,
    finalize_ept_cluster,
    process_ept_cluster,
)
from .spatial import create_cluster_bboxes, create_raster_chunks

__all__ = [
    "calculate_light_obstruction_angles",
    "calculate_light_obstruction_angles_by_cluster",
    "create_cluster_bboxes",
    "download_building_footprints",
    "get_usgs_ept_metadata",
    "list_usgs_ept_projects",
    "search_ept_projects",
    "select_ept_projects",
    "create_ept_dem_pipeline",
    "create_ept_dsm_pipeline",
    "create_raster_chunks",
    "execute_with_retry",
    "process_ept_cluster",
    "finalize_ept_cluster",
    "rasterize_building_footprints",
]
