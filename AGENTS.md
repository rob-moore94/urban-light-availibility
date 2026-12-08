# AGENTS.md

## Project Overview

This project aims to develop an Urban Light Availability Index (ULA) using LiDAR-derived elevation data and solar geometry to estimate direct sunlight availability at individual tree locations and eventually across continuous raster surfaces.

The project is developed incrementally. AGENTS.md should be updated as new processing steps are introduced.

The current building-footprint step acquires cloud-hosted ORNL USA Structures
polygons for raster-backed clusters and creates a binary building raster on
each existing DSM grid.

## Development Rules

- Use Python only.
- Use Pixi exclusively for environment and package management. Do not recommend Conda or standalone pip installations.
- Use the existing `pixi.toml` configuration.
- Keep reusable functions in topic-specific Python files under `src/`.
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
- `src/spatial.py`: AOI clustering and raster-chunk generation.
- `src/lidar_discovery.py`: USGS EPT discovery and project selection.
- `src/raster_processing.py`: DEM/DSM pipeline and raster processing, including the 360-direction light-obstruction utility and building-type classification.
- `src/building_footprints.py`: Cloud building-footprint acquisition and DSM-grid rasterization.
- `src/solar_processing.py`: Timezone-aware timestamp generation, cluster-center solar positions, Solar Availability Index calculations, and tabular exports.
- `src/utils.py`: Compatibility exports for existing imports.
- `test/`: Unit tests.
- `notebook/`: Processing examples, testing, and visualization, including `building_footprints_example.ipynb`.
- `beta_code/`: Preliminary code from previous project versions.
- `output_data/spatial_processing/`: Projected points, cluster bounding boxes, and raster chunk indexes.
- `output_data/lidar_discovery/`: EPT search reports and selected-project tables.
- `output_data/light_obstruction/`: Optional obstruction line shapefile and directional/point-summary CSVs.
- `output_data/building_footprints/`: Per-cluster clipped building GeoPackages and acquisition/rasterization report.
- `output_data/solar_position/`: Cluster-center solar azimuth/elevation tables and location/method metadata.
- `output_data/solar_availability/`: Optional point-level weighted and binary Solar Availability Index summaries, selected-point timestamp details, and metadata.
- `raster_data/`: Cluster rasters and temporary chunk-processing inputs.

## Raster Output Requirements

- Each completed cluster provides one filled DEM (`cluster<ID>_DEM_filled.tif`) and one DSM (`cluster<ID>_DSM.tif`).
- The filled DEM is the only DEM used for light-obstruction calculations.
- New cluster finalization uses an intermediate raw DEM only during processing. It removes that intermediate only after the filled DEM has been written and grid-validated against the DSM.
- Existing unfilled DEM files are legacy data and must not be deleted without user approval.
- Final DEM and DSM pairs must match in CRS, resolution, extent, dimensions, and pixel alignment.
- Building rasters are written as `cluster<ID>_buildings.tif` alongside the filled DEM and DSM. They must use the exact corresponding DSM grid and must not resample or modify the elevation rasters.
- Building class values are `1` for building and `0` for non-building. DSM-invalid cells, when present, use `255` as explicit NoData; zero is always a valid class.
- `all_touched=False` is the default rasterization rule, so pixels are primarily classified by their centers. `all_touched=True` includes every touched boundary pixel and can expand building footprints.

## Light Obstruction Processing

- `calculate_light_obstruction_angles()` processes one explicitly supplied filled DEM/DSM pair and returns directional results plus a point-coverage report.
- `calculate_light_obstruction_angles_by_cluster()` discovers filled DEM/DSM pairs, assigns each point once, validates coverage and alignment, and combines results in the input point CRS.
- The cluster function reports omitted point counts and IDs, missing/invalid raster pairs, coverage or assignment issues, and directional raster-data gaps.
- Optional exports include all directional records in CSV, point summaries (including `w_mean_ang`) in CSV, and obstruction-only line geometries in a shapefile. The CSV retains full field names; shapefile fields use documented short aliases.
- Points without suitable LiDAR coverage or valid origin raster values are omitted from calculation results and must be counted in notebook output.
- A single user-supplied north correction is applied uniformly to raster clusters. Do not infer per-cluster grid convergence without approval.

## Solar Position Processing

- `generate_timestamps()` creates timezone-aware timestamps for every valid calendar day in the inclusive start/end months and years. The daily start is included; the end hour is included when it falls on the selected interval. Nonexistent daylight-saving times are skipped, repeated times are retained as distinct chronological instants, and invalid inputs raise errors.
- The initial growing-season configuration is May 1 through September 30, 2026, 4 AM–10 PM America/New_York time at 10-minute intervals. It produces 16,677 timestamps; retain below-horizon values.
- `calculate_solar_positions()` uses each existing cluster bounding box's center in its projected CRS, transforms that center to EPSG:4326, then calls pvlib once per cluster with the complete timestamp index. It stores true-north azimuth and geometric `elevation` as Float32; do not use apparent elevation or round the stored azimuth.
- The output tables are wide format with matching timezone-aware timestamp indexes and `cluster<ID>` columns. `export_solar_positions()` supports CSV, Parquet, or both; Parquet preserves the timezone name and Float32 values, and CSV writes timestamps with UTC offsets. Cluster locations and calculation metadata are recorded alongside the tables.
- Solar-position files are written to `output_data/solar_position/`. Existing outputs are not overwritten unless `overwrite=True`; choose a separate output directory for another analysis configuration when keeping both runs.
- Cluster-center tables are exploratory, not proof of point-level equivalence. In the 2026 assessment of five sample points in the largest existing bbox (cluster 1), one-degree azimuth rounding differed from the bbox center at 6.673% of timestamps when center elevation was at least 20°. Do not assume center values select the same obstruction direction at every point; review [NOTES.md](./NOTES.md) and complete additional spatial assessment before using these values for point-level availability calculations.

## Solar Availability Index Processing

- `classify_obstruction_types()` in `src/raster_processing.py` joins each maximum-obstruction direction to its existing line endpoint and samples the aligned building raster. It classifies directions as `building`, `non_building`, `none`, or `unknown`; it does not recalculate obstruction angles.
- Classified directional records can be exported to `output_data/light_obstruction/classified_obstruction_angles.parquet` (or CSV/both) without overwriting existing files unless requested.
- `calculate_solar_availability_index()` in `src/solar_processing.py` combines each point's complete 360-direction table with the existing timezone-aware cluster-center solar tables. It reuses a point's existing cluster assignment when provided; otherwise it assigns by unique containment in the existing cluster bounding boxes. It retains every input point and reports missing, invalid, ambiguous, or incomplete data rather than substituting zero.
- Solar timestamps are eligible only when geometric elevation is strictly above 0 degrees and at least the configured threshold (20 degrees by default). Pool eligible timestamps with equal weight; do not average daily or monthly scores first.
- The primary weighted SAI uses 1 for lit, 0 for shaded by a building, and `non_building_shade_weight` (default 0.5) for shaded by non-building obstruction. A valid shaded direction with unknown obstruction type is excluded from the weighted denominator; a lit direction with unknown type still contributes 1.
- The binary SAI is the simple mean of lit=1 and shaded=0 for valid obstruction angles, regardless of building or non-building class. A shaded unknown-type direction contributes 0 to this score.
- Any selected direction with incomplete obstruction raster coverage, including `partial_missing`, is invalid for both scores. Missing angles or missing directional records are also excluded. Report eligible timestamps, partial-coverage exclusions, other invalid observations, binary and weighted denominators, and unknown-type shaded exclusions separately.
- Convert true solar azimuth to the local projected-grid bearing using `round_half_up((solar_azimuth - meridian_convergence - obstruction_north_correction) % 360)`. The calculation uses point-specific local meridian convergence, rounds half-degree values upward, and wraps 359.5 degrees to direction 0. Apply the north correction once at lookup time; provide explicitly the same correction that was used to generate the obstruction directions.
- The solar inputs remain cluster-center approximations. The SAI does not recalculate solar positions at each point; keep the documented 6.673% one-degree lookup discrepancy in mind and do not claim point-specific solar equivalence.
- The function returns an input-CRS summary GeoDataFrame, optional timestamp details for selected point IDs only, and a processing report. Optional CSV, Parquet, and JSON exports go to `output_data/solar_availability/` and are protected from accidental overwrite.

## Building Footprint Acquisition and Rasterization

- Source: [ORNL USA Structures on Source Cooperative](https://source.coop/wherobots/usa-structures), prioritizing the public GeoParquet product.
- Use every listed GeoParquet object and do not filter by occupancy class. Source layouts may change; discover the current object inventory rather than assuming occupancy-partition directory names.
- Read row-group bbox statistics and request only candidate Parquet byte ranges. Require the server to honor HTTP Range requests; fail explicitly rather than downloading a complete national object if range access or spatial pruning is unavailable.
- Apply exact geometry intersection after the bbox prefilter. Use each matching DSM's full extent as the query/clip extent; cluster bounding-box layers can be slightly smaller after raster-grid alignment.
- Validate the filled DEM and DSM pair before acquisition. A missing pair is reported and is not interpreted as an area without buildings. Distinguish a successful query with zero intersecting buildings from a failed or incomplete query.
- `download_building_footprints()` exports clipped per-cluster GeoPackages to `output_data/building_footprints/` and records source object metadata, query status, feature counts, bytes read, paths, and warnings/errors in `building_footprints_report.csv`.
- Reuse a cached GeoPackage only when its source inventory and raster grid still match. The rasterizer can also accept a local vector path or GeoDataFrame instead of requiring the ORNL source.
- `rasterize_building_footprints()` uses Rasterio rasterization on the exact DSM grid and writes the binary output to `raster_data/`. It reports building/non-building/NoData pixel counts, building-area percentage, CRS, dimensions, alignment, paths, and errors.
- Do not create a zero-filled building raster after a failed or incomplete footprint query. Do not modify DEM, DSM, or light-obstruction calculations as part of this step.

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

Building footprints: ORNL USA Structures GeoParquet hosted by Wherobots on Source Cooperative. Use HTTP byte-range reads and Parquet row-group spatial statistics; retain only exact-clipped cluster features locally.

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
| Daily analysis window | 4 AM–10 PM |
| Timestamp interval | 10 minutes |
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
- Clipped building footprints as per-cluster GeoPackages.
- DSM-aligned binary building classification rasters and a per-cluster processing report.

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
- Building footprint acquisition distinguishes successful empty queries from failures and reads only spatially relevant Parquet row groups.
- Each building raster contains only `0`, `1`, and the explicit DSM NoData value where applicable, and exactly matches its reference DSM grid.
