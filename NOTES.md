# Light Index v2 — Cloud LiDAR Processing Development Report

**Date:** November 22, 2026  
**Project:** Solar Availability Index (SAI)  
**Current stage:** Cloud-hosted LiDAR acquisition and DEM/DSM generation  
**Primary dataset:** USGS 3DEP — MA_CentralEastern_1_2021  
**Development environment:** Python, Pixi, JupyterLab, PDAL, GeoPandas, Rasterio

## 1. Project Overview

The Light Index project aims to develop a Solar Availability Index (SAI) that estimates sunlight availability at individual tree locations using LiDAR-derived information about surrounding obstacles.

The eventual SAI will use terrain and surface elevations to estimate the height and direction of obstructions surrounding each tree. These obstruction measurements will be combined with solar azimuth and elevation calculations to determine when direct sunlight reaches individual locations.

An important requirement is the ability to process LiDAR data efficiently across different geographic locations without manually downloading large point-cloud datasets.

Version 1 of this project encountered substantial difficulties accessing cloud-hosted LiDAR data. Although small raster-processing tests succeeded, larger queries repeatedly failed when PDAL attempted to retrieve EPT hierarchy or point-cloud tile resources.

Version 2 was created to rebuild the workflow incrementally, retaining components that worked while introducing and validating one new processing step at a time.

The current goal is to generate spatially aligned 1-meter Digital Elevation Models (DEMs) and Digital Surface Models (DSMs) for each selected study-area cluster.

## 2. Input Data and Spatial Clustering

The workflow begins with a CSV containing tree locations or other sample points. Coordinates are stored in columns named `x` and `y`, representing longitude and latitude in EPSG:4326.

The `create_cluster_bboxes()` utility function reads these points using pandas and converts them into a GeoPandas GeoDataFrame.

The function uses GeoPandas `.estimate_utm_crs()` to identify an appropriate projected coordinate system based on the geographic location of the input data. This avoids permanently hardcoding a Massachusetts-specific CRS and allows the workflow to be adapted to other regions.

Projection is important because clustering distances and spatial buffers must be calculated in meters rather than decimal degrees.

Spatial clusters are identified using DBSCAN (Density-Based Spatial Clustering of Applications with Noise). The current configuration uses a 500-meter neighborhood distance and `min_samples=1`.

With this configuration, nearby points are grouped together, including points connected through chains of neighboring observations. Every point is assigned to a cluster.

For each cluster, the function calculates the minimum and maximum coordinates and generates a rectangular bounding box. A 100-meter buffer is added to provide additional spatial context surrounding the sample points.

These bounding boxes are exported to `output_data/spatial_processing/cluster_bboxes.shp`.

The purpose of clustering is to reduce unnecessary LiDAR access. Instead of retrieving one enormous dataset covering geographically separated trees, the workflow can independently request data for smaller areas of interest.

One limitation is that DBSCAN can form large clusters when points are connected by long chains of nearby observations. The chosen clustering distance should therefore be evaluated for different spatial distributions.

## 3. Cloud LiDAR Data Discovery

The project uses publicly accessible LiDAR datasets from the USGS 3D Elevation Program (3DEP).

The primary cloud source is the public AWS S3 bucket:

`usgs-lidar-public`

The LiDAR data are organized using Entwine Point Tiles (EPT), a cloud-optimized point-cloud structure that allows spatial subsets of very large datasets to be accessed without downloading an entire acquisition.

An EPT dataset contains an `ept.json` metadata file, an `ept-hierarchy/` directory describing how the data are spatially organized, and an `ept-data/` directory containing the actual point-cloud tiles, commonly stored as compressed LAZ files.

The project uses three utility functions for dataset discovery.

`list_usgs_ept_projects()` uses boto3 to list project directories in the public AWS bucket. The connection uses unsigned requests, meaning no AWS credentials are required. An optional prefix can restrict the search to project names beginning with a specified string, such as `MA_`.

`get_usgs_ept_metadata()` retrieves the `ept.json` file for a selected project using Python requests. This provides information about dataset bounds, spatial reference systems, point counts, and available point dimensions without retrieving point-cloud records.

`search_ept_projects()` combines these operations to identify projects whose published spatial extents intersect the cluster bounding boxes. It reports project names, EPT URLs, source CRSs, and approximate bounding-box overlap percentages.

One important limitation is that the EPT dataset bounds represent a rectangular spatial extent rather than the exact footprint of the LiDAR acquisition. A reported 100% overlap does not guarantee complete point-cloud coverage.

Additionally, prefix-based searches depend on project naming conventions and should not be interpreted as comprehensive geographic searches.

## 4. Dataset Selection

After identifying candidate datasets, the `select_ept_projects()` function allows users to specify which LiDAR project should be used for each cluster.

The selections are recorded in `output_data/lidar_discovery/selected_ept_projects.csv`.

For the initial Massachusetts analysis, the project identified the `MA_CentralEastern_1_2021` dataset as a candidate for clusters 0 and 2.

Another available dataset, `MA_NE_CMGP_Sandy_Z19_A1_2015`, also intersected these clusters according to the preliminary bounding-box comparison.

The 2021 acquisition was selected for the current workflow.

Clusters without a selected cloud dataset are excluded from cloud processing. The longer-term plan is to introduce a fallback that uses locally stored LiDAR for areas without suitable cloud-hosted data.

This fallback has not yet been implemented.

## 5. Scientific Concepts: DEM and DSM Generation

Two elevation surfaces are necessary for the eventual SAI calculations.

A Digital Elevation Model (DEM) represents the underlying terrain elevation. It is generated using LiDAR returns classified as ground, corresponding to LAS classification 2.

A Digital Surface Model (DSM) represents the uppermost observed surfaces, including vegetation, buildings, and terrain.

The difference between these surfaces produces a normalized Digital Surface Model:

`nDSM = DSM - DEM`

The nDSM represents the approximate height of above-ground objects and is important for calculating obstruction angles.

Both rasters must use the same coordinate reference system, spatial resolution, extent, and pixel alignment. Otherwise, subtracting the DEM from the DSM could produce incorrect object heights.

The chosen output resolution is 1 meter.

For the Massachusetts test data, the EPT source has a horizontal CRS of EPSG:3857. The processing pipeline reprojects point coordinates into the estimated UTM coordinate system, EPSG:32619.

EPSG:32619 uses meters, making it appropriate for distance calculations and 1-meter raster generation.

The source vertical datum still needs independent verification from acquisition documentation before the outputs are used for scientific interpretation.

## 6. DEM Rasterization Using IDW

The DEM is created using ground-classified LiDAR points and inverse distance weighting (IDW).

IDW estimates elevation at a raster cell using surrounding point elevations, assigning greater influence to nearby observations.

The current PDAL rasterization uses `writers.gdal` with `output_type="idw"`, a 1-meter cell resolution, and a 2-meter search radius.

The approach produces relatively smooth local elevation estimates but can leave missing cells in areas where ground-classified returns are sparse.

This is particularly relevant under buildings and dense vegetation, where the LiDAR sensor may record relatively few ground returns.

In the original 101 × 101-cell test, approximately 29.96% of DEM cells were missing.

The later 250 × 250-cell test had only 2.46% missing DEM cells, reflecting different spatial patterns of available ground returns.

The EPT point-cloud schema includes `Classification` and `ClassFlags`, but does not expose a separate `Withheld` dimension. The current ground filter therefore uses `Classification == 2`. More detailed handling of classification flags remains a potential improvement.

## 7. DSM Rasterization

The DSM uses a different rasterization strategy because the goal is to represent the highest surface elevation within each raster neighborhood.

The PDAL writer uses `output_type="max"` and a 0.71-meter search radius.

The current point filter excludes classifications 7 and 18, representing standard noise categories, while retaining other surface returns.

In the 101 × 101-cell test, the DSM had approximately 0.01% missing data.

In the first 250 × 250-cell test, approximately 0.04% of DSM cells were missing.

The DSM is substantially more complete than the DEM because it uses ground, vegetation, building, and other surface returns rather than only ground-classified points.

For future scientific processing, classification flags and potential outlier elevations should be examined to ensure that anomalous returns do not create artificially tall obstructions.

## 8. DEM Interpolation Experiments

Because the original DEM contains missing elevations, several interpolation methods were tested before developing the full-extent workflow.

The first method used GDAL FillNodata through Rasterio's `fillnodata()` function.

This method estimates missing elevations from nearby valid raster cells using inverse-distance weighting.

Initial tests used smaller search distances, but a 30-pixel maximum search distance was required to fill the missing cells in the small sample DEM.

The output was compared visually with an independently generated DEM from the earlier local LiDAR workflow. Elevation values appeared closely aligned, although some localized variation was observed in the interpolated areas.

Triangulated Irregular Network (TIN) interpolation was also evaluated.

TIN interpolation constructs triangular surfaces between known elevation observations and uses linear interpolation to estimate elevations within each triangle.

Two TIN approaches were tested. The first triangulated valid raster cells from the original IDW DEM. The second retrieved original ground-classified EPT points and used SciPy's `LinearNDInterpolator` to interpolate directly from their X, Y, and Z coordinates.

The direct TIN experiment included a 30-meter spatial buffer to reduce missing interpolation results near raster boundaries.

All methods produced broadly similar terrain elevations, but the TIN methods showed more visible triangular facets. These arise because linear TIN interpolation creates planar triangular surfaces with changes in slope between neighboring triangles.

The IDW plus GDAL FillNodata method produced the smoothest-looking surface in the visual comparison.

For the current project, IDW rasterization followed by GDAL FillNodata was selected as the baseline processing method.

This selection is based primarily on visual inspection, agreement with earlier outputs, and workflow simplicity. A formal interpolation accuracy comparison using independent or withheld ground elevations has not yet been completed.

## 9. Cloud-Based Point-Cloud Processing with PDAL

The project uses PDAL (Point Data Abstraction Library) to process LiDAR data directly from cloud storage.

The `readers.ept` stage retrieves point-cloud records associated with a specified spatial extent. It accesses EPT metadata, hierarchy files, and relevant LAZ tiles as required.

The reader is followed by a reprojection stage and point filtering appropriate for DEM or DSM generation.

Finally, `writers.gdal` generates local GeoTIFF files.

An important distinction is that the original complete point-cloud dataset is not downloaded to local storage.

Instead, PDAL transfers the EPT resources needed to process the requested area. These data are decoded and processed locally, and only the final raster products are intentionally retained.

Therefore, the workflow is cloud-native in terms of data access, but the computation itself runs on the user's local computer.

This is not equivalent to executing PDAL on an AWS cloud computing instance.

The primary computational advantages are reduced data transfer, avoiding large permanent LiDAR downloads, and processing only relevant geographic subsets.

## 10. AWS Endpoint Troubleshooting

One of the most significant difficulties in both versions of the project has been intermittent failures when PDAL reads EPT resources through HTTPS.

Initial processing used the virtual-hosted AWS endpoint:

`https://usgs-lidar-public.s3.us-west-2.amazonaws.com/MA_CentralEastern_1_2021/ept.json`

Some requests succeeded, but larger processing attempts failed when PDAL tried to read hierarchy resources or LAZ tiles.

One failed resource was:

`ept-hierarchy/6-11-36-31.json`

A direct Python requests test returned HTTP 200, successfully downloaded 33,871 bytes, and parsed 1,390 hierarchy entries.

This confirmed that the resource was accessible and contained valid JSON, even though PDAL had failed to read it.

An alternative AWS path-style endpoint was tested:

`https://s3-us-west-2.amazonaws.com/usgs-lidar-public/MA_CentralEastern_1_2021/ept.json`

This endpoint successfully processed the original 250-meter DEM and DSM tests.

Both URLs reference the same publicly accessible AWS bucket and underlying dataset. The change affects how the resource is addressed rather than the LiDAR acquisition itself.

However, later tests also experienced occasional failures using the alternative endpoint.

The current evidence therefore suggests intermittent behavior in PDAL's remote data access rather than establishing that one endpoint completely solves the issue.

The path-style endpoint is retained because it produced successful processing results, but it is not assumed to be universally reliable.

## 11. Chunk-Based Processing Strategy

To reduce the computational burden and improve the reliability of large-area processing, the cluster bounding boxes are divided into smaller spatial chunks.

The `create_raster_chunks()` function divides each cluster into approximately 250 × 250-meter sections.

At 1-meter resolution, a full-sized chunk contains 62,500 raster cells.

Each chunk has a unique identifier and retains its parent cluster ID.

Chunk boundaries are aligned to the output raster grid so the completed GeoTIFFs can be combined without unnecessary resampling.

An additional 3-meter buffer is used when querying EPT points. This buffer provides neighboring observations for raster cells near chunk boundaries.

Importantly, the query buffer does not expand the output raster extent. Each output remains limited to its original chunk boundaries.

This approach helps reduce edge effects in raster interpolation while keeping adjacent output rasters on a consistent grid.

Chunking also limits the amount of point-cloud data processed in an individual request. However, it may increase the number of HTTP requests and does not eliminate remote-read failures.

## 12. Why Chunking Is Computationally Useful

Processing an entire cluster in one PDAL operation can involve a large number of hierarchy and point-cloud resources.

A single failure in a large request may interrupt the entire operation, potentially requiring substantial work to be repeated.

Chunking divides the processing into independent tasks.

If one chunk fails, the remaining successful chunks can be preserved. The failed chunk can be processed again without regenerating all earlier outputs.

Chunking also reduces peak processing requirements, because each PDAL execution works with a relatively small geographic area.

This is particularly useful for point-cloud processing, where the number of observations can be much larger than the number of output raster cells.

The current workflow processes chunks sequentially rather than launching multiple jobs simultaneously.

Sequential processing was chosen to avoid adding concurrency-related complexity while diagnosing intermittent EPT access failures.

Parallel processing may become useful later, but should be introduced only after the sequential workflow is reliable and its resource requirements are understood.

## 13. Retry Mechanism and Error Handling

A reusable `execute_with_retry()` function was introduced to handle intermittent PDAL failures.

The function accepts a PDAL pipeline and an execution function. If execution raises an appropriate exception, the operation is attempted again up to a specified maximum.

The current configuration allows three attempts with a three-second delay between failures.

This is useful because some EPT read failures disappear when the same request is repeated.

For example, one chunk initially failed while reading `ept.json`, but a subsequent attempt successfully generated the DEM without changing the pipeline configuration.

Another request failed when PDAL attempted to read LAZ tiles within the EPT hierarchy.

These observations indicate that at least some failures are transient rather than permanent data availability problems.

The retry method does not attempt to ignore unreadable EPT resources.

The `ignore_unreadable` parameter remains set to `False`, so the pipeline reports missing or unreadable resources instead of silently generating potentially incomplete rasters.

The automated cluster-processing function also removes potentially incomplete output files before retrying an unsuccessful operation.

This prevents a partially written GeoTIFF from being mistaken for a successfully completed raster.

PDAL is executed through a separate operating-system subprocess rather than directly through the Python PDAL interface.

This isolation is important because errors in PDAL's underlying compiled libraries can terminate the process. Executing PDAL separately reduces the risk of crashing the entire Jupyter kernel.

## 14. Resumable Cluster Processing

The `process_ept_cluster()` utility function combines EPT selection, chunk processing, raster validation, retry behavior, and progress reporting.

For each cluster, the function identifies the selected EPT project and retrieves the corresponding chunk geometries.

It then constructs the DEM and DSM pipelines for each chunk.

Before executing a pipeline, the function checks whether the expected output GeoTIFF already exists and passes basic validation.

The validation examines the coordinate reference system, spatial extent, resolution, NoData value, band count, and presence of valid raster cells.

If an existing raster passes these checks, the function skips processing that raster.

If the raster is missing or invalid, PDAL is executed with the retry mechanism.

The processing report records the cluster ID, chunk ID, raster type, success status, number of attempts, output file path, and reported errors.

The report is exported to:

`raster_data/cluster0_processing_report.csv`

This creates a resumable workflow. If processing is interrupted, the same function can be executed again and should skip previously validated outputs.

A limitation is that the current validation does not independently confirm that every expected EPT resource was retrieved. It also does not record a complete configuration fingerprint for each output.

These checks should be strengthened before changing processing parameters or using the results as final scientific products.

## 15. Two-Chunk Mosaic Validation

Before attempting full-cluster processing, two adjacent 250-meter chunks were successfully generated and mosaicked.

Rasterio's `merge()` function was used to combine the adjacent DEM rasters and the adjacent DSM rasters.

The resulting mosaics were visually inspected for gaps, discontinuities, and obvious alignment errors.

Both mosaics had dimensions of 250 × 500 pixels at 1-meter resolution.

The DEM mosaic contained 3,713 missing cells, corresponding to 2.97% of the raster.

The DSM mosaic contained 77 missing cells, corresponding to 0.06% of the raster.

The results demonstrated that independently generated chunks could be combined into spatially coherent raster products.

No obvious chunk boundary discontinuities were observed in the visual inspection.

This was an important validation before attempting full-cluster automation.

## 16. Full-Cluster Processing

The automated processing function was subsequently tested on cluster 0.

Initial console output showed successful processing of multiple DEM and DSM chunks.

Some chunks completed on their first attempt, while others encountered temporary errors reading EPT metadata or LAZ tiles.

For example, chunk 2 initially failed when accessing `ept.json`, but its DEM completed on a subsequent attempt.

Chunk 6's DSM initially failed while accessing EPT data tiles, including:

`ept-data/9-94-294-254.laz`

`ept-data/10-188-588-509.laz`

These errors were captured by the retry mechanism instead of immediately terminating the entire cluster-processing workflow.

At the time of this report, the full-cluster operation was still running. Therefore, complete processing of cluster 0, successful mosaicking of all chunks, and final DEM interpolation have not yet been confirmed.

The workflow should be evaluated using the complete processing report once execution finishes.

## 17. Final Raster Mosaicking and DEM Gap Filling

The planned `finalize_ept_cluster()` function combines successfully completed chunks into full-extent raster products.

Before mosaicking, it checks the processing report to confirm that every required DEM and DSM chunk has been successfully generated.

The function uses Rasterio to mosaic the DEM chunks and DSM chunks independently.

The raw DEM mosaic is an intermediate used only while generating the filled DEM. New runs do not retain this intermediate as a final raster. Existing raw DEM files remain untouched.

GDAL FillNodata is then applied to the complete DEM mosaic using a 30-pixel maximum search distance and zero smoothing iterations.

Applying FillNodata after mosaicking is important because the interpolation can use valid elevations across chunk boundaries.

If interpolation were applied independently to each chunk, the outer boundaries could produce different estimates and create artificial seams.

The final products for cluster 0 are:

`raster_data/cluster0_DEM_filled.tif`

`raster_data/cluster0_DSM.tif`

Only the filled DEM is used for downstream light-obstruction calculations. The raw DEM can still exist from an earlier run; it is legacy data and should not be deleted without approval.

The final DEM and DSM must be checked for identical raster transforms, CRS, resolution, dimensions, and bounds.

Missing elevations should also be quantified after the 30-meter filling operation because FillNodata does not guarantee that every missing cell will be successfully interpolated.

## 18. Current Project Structure

The project is organized around a Pixi-managed Python environment.

The `pixi.toml` file defines software dependencies and environment activation.

The Pixi environment exposes the project root through the `PIXI_PROJECT_ROOT` environment variable. This is important because JupyterLab may launch with the `notebook/` directory as its working directory.

Using `PIXI_PROJECT_ROOT` allows notebook code to reference input and output folders consistently without relying on the current working directory.

Reusable functions are stored in `src/utils.py`, while Jupyter notebooks are used for testing, visualization, and interpreting intermediate results.

The principal project directories are:

```text
light-index-v2/
    pixi.toml
    AGENTS.md
    src/
        spatial.py
        lidar_discovery.py
        raster_processing.py
        utils.py
    notebook/
    input_data/
    output_data/
        spatial_processing/
            cluster_bboxes.shp
            raster_chunks.shp
        lidar_discovery/
            ept_search_report.csv
            selected_ept_projects.csv
        light_obstruction/
            obstruction_lines.shp
            directional_angles.csv
            point_summary.csv
    raster_data/
        cluster0_DEM_filled.tif
        cluster0_DSM.tif
        chunks/
            cluster0/
```

The cluster processor uses only filled DEM/DSM pairs and reports points without adequate LiDAR coverage. Raw DEM files from previous runs may remain as legacy data; newly finalized clusters do not retain raw DEM mosaics.

## 19. Current Scientific and Computational Limitations

Several important limitations remain.

The AWS EPT data source is publicly accessible, but PDAL remote-read failures have not been completely eliminated. Retries improve operational reliability but do not identify or resolve the underlying network or library issue.

The EPT project bounds are only an approximate measure of geographic coverage. A matching project does not guarantee valid LiDAR observations throughout every cluster.

The source vertical datum requires verification.

The classification flags, including withheld and overlap information, have not been fully incorporated into raster filtering.

The chosen DEM interpolation method is currently supported by visual comparisons rather than formal independent accuracy assessment.

Large gaps in ground-return coverage could produce inaccurate interpolated terrain elevations, especially beneath extensive buildings or dense vegetation.

The DSM may contain unusually high returns or other artifacts that require quality checks.

The current chunk validation confirms fundamental raster properties but cannot completely verify data provenance, source completeness, or scientific accuracy.

Resuming an interrupted process assumes the same dataset, rasterization parameters, and software behavior are being used.

Finally, full-cluster mosaicking and DEM interpolation remain pending until all required chunks successfully complete.

## 20. Next Steps

The immediate priority is to allow the current cluster 0 processing operation to finish and examine its processing report.

Any failed chunks should be retried without unnecessarily reprocessing successful chunks.

Once every required DEM and DSM chunk passes validation, the full-cluster mosaics can be generated.

The raw DEM mosaic should then be processed using GDAL FillNodata with the selected 30-meter search distance.

The resulting DEM and DSM should be inspected for unexpected gaps, chunk-boundary artifacts, elevation outliers, and differences from the earlier locally processed LiDAR products.

After completing cluster 0, the same workflow can be applied to other clusters with selected AWS EPT datasets.

Later development should include stronger raster quality assessment, automated identification of processing gaps, verification of vertical reference information, and a fallback procedure for locally stored LiDAR datasets.

Only after the DEM/DSM generation workflow is sufficiently reliable should the project proceed to normalized surface heights, obstruction-angle calculations, and the Solar Availability Index.

## 21. Overall Progress and Key Lessons

Light Index v2 has successfully established the essential components of a cloud-native LiDAR-to-raster workflow.

The project can read input point data, identify spatial clusters, generate buffered bounding boxes, discover public AWS EPT datasets, select suitable projects, and request spatial subsets of very large cloud-hosted point clouds.

Small DEM and DSM products have been successfully generated at 1-meter resolution.

Two adjacent processing chunks have been successfully mosaicked, and an automated full-cluster processing workflow is now being tested.

The most important computational lesson is that large cloud-hosted LiDAR datasets should not necessarily be processed in one operation.

Dividing the study area into smaller spatial chunks, processing each independently, executing PDAL in isolated subprocesses, retrying intermittent failures, and preserving validated outputs makes the workflow more manageable and recoverable.

The most important scientific lesson is that generating a raster is only the first step. Terrain interpolation, point classification, surface representation, coordinate alignment, and source completeness all influence the accuracy of subsequent obstruction-height and solar availability calculations.

The project is now transitioning from successful small-area experiments toward reproducible, full-extent cloud-based LiDAR processing.

---

**Status as of November 22, 2026:** Discovery, selection, small-area DEM/DSM generation, chunking