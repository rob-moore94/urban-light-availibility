# AGENTS.md

## Project Overview

This project aims to develop an Urban Light Availability Index (ULA) using LiDAR-derived elevation data and solar geometry to estimate direct sunlight availability at individual tree locations and eventually across continuous raster surfaces.

The project is developed incrementally. AGENTS.md should be updated as new processing steps are introduced.

## Development Rules

- Use Python only.
- Use Pixi exclusively for environment and package management. Do not recommend Conda or standalone pip installations.
- Use the existing `pixi.toml` configuration.
- Keep reusable functions in `src/` folder assigning functions to a topic based python file.
- Use notebooks for testing, demonstrations, visualization, and inspecting results. Notebook should contain annotations to highlight user-defined paramters
- Utility functions should not generate plots.
- Prioritize readability, interpretability, and scientific accuracy over computational optimization.
- Include clear comments and docstrings explaining functions and scientific assumptions.
- Use GeoPandas for vector spatial operations.
- Prefer cloud-native and lazy-loading workflows where appropriate.
- Use Dask when justified by dataset size.
- Write meaningful unit tests, including edge cases and incorrect inputs.
- Do not modify tests simply to make failing code pass.
- Do not modify existing utility functions without permission.
- Implement and test one major processing step at a time.
- Do not implement future processing steps unless explicitly requested.
- Do not create unnecessary files or introduce unnecessary dependencies.
- Do not change scientific assumptions or methodological decisions without user approval.
- If an approach repeatedly fails, stop and report the issue rather than introducing increasingly complicated workarounds.
- Add simply worded but detailed annotations for all code.

## Project Structure

- `pixi.toml`: Environment configuration and tasks.
- `src/utils.py`: Reusable Python functions.
- `test/`: Unit tests.
- `notebook/`: Processing examples, testing, and visualization.
- `beta_code/`: Preliminary code from previous project versions.

## Input Data

- CSV containing `x` and `y` coordinate columns.
- Input coordinates are in EPSG:4326 (longitude, latitude).
- Input points may represent trees or other locations of interest.
- Input points may occur in one or multiple geographically separated clusters.
- Optional column containing point-specific reference heights in meters.
- User-defined spatial and temporal parameters.

Use a projected CRS with meter units for spatial distance, buffering, and obstruction angle calculations. Explicitly handle reprojection and coordinate transformations.

## Data Sources

Primary: USGS 3D Elevation Program (3DEP) cloud-optimized LiDAR data hosted on AWS.

Secondary: Microsoft Planetary Computer STAC API, where relevant LiDAR datasets are available.

Prioritize cloud-native access rather than downloading complete LiDAR datasets.

`MA_CentralEastern_1_2021` and `MA_CentralEastern_2_2021` are confirmed to contain streamable EPT data.

Do not assume all LiDAR datasets are available through the same catalog or have corresponding pre-generated DEM and DSM rasters.

## Phase 1: LiDAR Discovery and Raster Processing

### Development Objectives

1. Read and validate input point coordinates.
2. Convert input points into a GeoDataFrame.
3. Identify spatial clusters and generate buffered areas of interest (AOIs).
4. Discover available cloud-optimized LiDAR datasets.
5. Evaluate dataset acquisition dates and spatial coverage.
6. Generate a metadata summary report.
7. Retrieve LiDAR data or elevation rasters for each AOI.
8. Generate or prepare DEM and DSM rasters.
9. Validate raster quality, resolution, extent, CRS, and pixel alignment.

The LiDAR discovery stage is complete.

DEM and DSM rasters must have matching spatial resolution, extent, CRS, and pixel alignment before proceeding with light obstruction calculations.

## Phase 2: Point-Based Urban Light Availability

### Development Objectives

1. Install and test `pvlib` for solar position calculations.
2. Develop a configurable timestamp generation function.
3. Develop a function to calculate solar azimuth and elevation across all timestamps.
4. Adapt the preliminary light obstruction methodology from `beta_code/angles_v1.ipynb`.
5. Establish a method for assigning reference heights and calculating absolute reference elevations for input points.
6. Calculate and retain 360 directional light obstruction triangles for each input point.
7. Develop a method to identify the obstruction triangle most closely aligned with solar azimuth for each timestamp.
8. Develop a method to compare solar elevation and light obstruction angles.
9. Assign binary light availability values to each input point for each timestamp.
10. Aggregate binary light availability values across the analysis period.
11. Validate point-based Urban Light Availability results.
12. Export point-based results as tabular and spatial data.

### Initial Parameters

| Parameter | Default |
|---|---|
| Analysis months | User-defined |
| Analysis year | User-defined |
| Daily analysis window | 10 AM–8 PM |
| Timestamp interval | 5 minutes |
| Time zone | User-defined |
| Reference height | User-defined column or numeric value in meters |
| Obstruction directions | 360 |
| Directional resolution | 1 degree |
| Solar position package | pvlib |
| Solar elevation metric | Geometric elevation |

Applicable parameters should be configurable by the user.

### Scientific Methodology

#### Geometry Considerations

The light obstruction triangle originates at the input point at a user-defined reference height above ground.

Reference height can be defined in two ways:

- A user-specified column in the input point data containing reference heights in meters.
- A universal numeric height in meters applied to all input points.

Calculate absolute reference elevation by adding the reference height to the ground elevation obtained from the DEM.

Use the same reference elevation for all 360 obstruction triangles associated with an individual input point.

Any estimation of tree height, temporal interpolation of tree height, or calculation of a proportion of tree height should occur separately from the light obstruction calculation function.

For tree-specific analyses, the reference height may represent 75% of total tree height. Where repeated tree height measurements are available, tree height may be estimated at the time of LiDAR acquisition using the preliminary methodology in `beta_code/angles_v1.ipynb`.

The solar triangle originates at the upper vertex of the selected light obstruction triangle.

Both solar elevation and light obstruction angles are measured relative to a horizontal plane. Incoming solar rays are assumed to be parallel at the spatial scale of the analysis.

Solar azimuth and obstruction directions must use the same directional convention and reference north before comparison.

All horizontal distances and vertical height differences used in geometric calculations must be expressed in meters.

#### Light Obstruction Angles

Adapt the preliminary methodology in `beta_code/angles_v1.ipynb` to the current project.

For each input point, calculate 360 directional light obstruction angles using the DEM and DSM.

Each directional obstruction is represented as a right triangle originating at the input reference elevation and extending toward the obstruction with the greatest elevation angle along that direction.

Retain the information necessary to reconstruct each obstruction triangle, including its direction, horizontal distance, vertical height difference, and obstruction angle.

Calculate the 360 obstruction triangles once per input point and reuse them across all timestamps. Do not recalculate obstruction geometry for individual timestamps.

#### Solar Position

Generate timestamps for the user-defined analysis period.

Use `pvlib` to calculate solar azimuth and solar elevation for each timestamp and input location.

Solar azimuth represents the horizontal direction of the sun, measured clockwise from geographic north.

Solar elevation represents the vertical angle of the sun relative to the horizontal plane.

Use timezone-aware timestamps to account for local time and daylight saving time.

#### Solar and Obstruction Angle Comparison

For each timestamp and input point, identify the obstruction triangle most closely aligned with the solar azimuth.

Initially, select the nearest obstruction direction at a resolution of one degree.

Compare solar elevation against the selected light obstruction angle for each timestamp.

- Solar elevation greater than obstruction angle: 1 (lit).
- Solar elevation less than or equal to obstruction angle: 0 (shaded).
- Sun at or below the horizon: 0 (unlit).

Timestamps when the sun is at or below the horizon must be excluded from the overall average of timestamps used to calculate the final ULA value.

Use vectorized numerical operations where appropriate to compare solar and obstruction angles efficiently.

#### Temporal Aggregation

Aggregate binary light classifications across timestamps to estimate the proportion of time each input point receives direct sunlight during the user-defined analysis period.

Only timestamps when the sun is above the horizon and within the user-defined daily analysis window should contribute to the final ULA calculation.

The final temporal aggregation method will be developed and evaluated later.

The index represents potential direct sunlight availability based on obstruction geometry and solar position, rather than measured solar radiation or cloud-adjusted sunlight availability.

### Pending Methodological Decisions

- Minimum and maximum obstruction search distances.
- Alignment of geographic north and projected grid north.
- Treatment of missing elevation data.
- Sensitivity to obstruction direction resolution and timestamp intervals.
- Temporal aggregation and normalization.
- Computational optimization for large numbers of input points.

These decisions should not be finalized without user approval.

### Development Objectives

1. Adapt the point-based light obstruction methodology to continuous raster processing.
2. Calculate Urban Light Availability for individual raster pixels.
3. Develop efficient processing methods for large spatial extents.
4. Export an Urban Light Availability raster matching the grid system of the DEM and DSM.
5. Validate raster-based results.

## Expected Outputs

- LiDAR dataset metadata report (CSV).
- Spatially aligned DEM and DSM rasters (GeoTIFF).
- Reference height and absolute reference elevation for each input point.
- Directional light obstruction statistics for each input point.
- Solar position statistics for each timestamp.
- Binary light availability classifications for each input point and timestamp.
- Aggregated Urban Light Availability statistics for each input point.
- Spatial point layer containing light obstruction and availability statistics.
- Continuous Urban Light Availability raster.

## Pixi Environment

Use the existing Pixi environment.

Preserve the following configuration in `pixi.toml`:

```toml
[activation.env]
PYTHONPATH = "${PIXI_PROJECT_ROOT}"
```

Run Python scripts, notebooks, and tests through Pixi.

## Definition of Done

A processing step is complete when:

- The function performs its intended task.
- Scientific assumptions and parameters are documented.
- Outputs have been inspected and validated.
- Relevant unit tests pass.
- The user has reviewed the results before development proceeds to the next major step.
