## Light Availibility Index code version 1
# Rob Moore - October 2026

This project is currently in beta testing stages. Users are encouraged to reach out to me over email with any questions or problems, robmoore@clarku.edu

This code repository aims to take an input table representative of points locations, requiring at a minimum a unique identifier and geographic coordinates. The overall goal of the project is to calculate light availbility of the input point locations from a user defined LiDAR dataset. We primarily utilize USGS 3DEP LiDAR data, thus this tool is limited to the U.S. without modifcations to code with utility functions (i.e. src/)

This is a pixi project, if users add package dependencies for their own modificaitons, then they should utilize pixi commands (e.g. pixi add) rather than conda or pip. To work within jupyter lab, users should run the following command in Terminal to get started: Run `pixi run jupyter lab` once working within project working directory.

Users should primarily work within the `light-availibility-workflow.ipynb` file to derive light availibility calculations. Users will be required to add their input point data table to the `input_data/` folder. Running code with the notebook will have them work through the following steps with many modifiable input parameters that will help adapt to users specific needs.

1) Project Setup - Establish project root to use as working directory, and import primary packages utilized in the notebook.

2) Load input data.

3) Spatial Clustering and Bounding Box Generation - This steps defines the boundaries for which LiDAR data will be processed. My primary use aims to acquire LiDAR data for clusters of trees within cities, where cities are dispersed across a larger spatial extent. So rather than download and process LiDAR point clouds for all space in between the cities, it will only search for data within the bounding boxes which are defined by the spatial clustering of your input points.

4) Cloud LiDAR Discovery - this step queries through the USGS LiDAR bucket to see which LiDAR data is available in Entwine Point Tile (EPT) format. Not all LiDAR data is availble via the cloud, particularly more recent USGS 3DEP Lidar Projects. If desired LiDAR data is not availble in the cloud, users should refer to `https://rockyweb.usgs.gov/vdelivery/Datasets/Staged/Elevation/LPC/Projects/` to manually download .laz tiles. In cell [17] of notebook, users will manullay define their chosen LiDAR project to each specific point cluster. Notebook is default to "MA_CentralEastern_1_2021" LiDAR project which matches sample point data provided.

5) LiDAR Raster Generation - LiDAR point clouds are processed into raster format for light availibility calculation. This section generates a Digital Elevation Model (DEM) and Digital Surface Model (DSM) for each cluster with a selected LiDAR project. The DEM represents ground elevation, while the DSM represents the elevation of above-ground surfaces, including buildings and vegetation. User will define raster resolution as well as chunk size. Raster resolution of 1m generally works well for USGS 3DEP LiDAR data to maximize spatial variation and not produce too many missing pixels from lack of point cloud data. Chunk size can be changed to optimize computational performance and speed. 250 chunk size has worked well for my purposes but this may change as more point datasets / LiDAR data sets are tested using this tool.

6) Raster Visualization and Quality Control - these test to ensure each clusters DEM/DSM rasters are perfectly alligned as well as the percentage of missing data. Missing data often occurs over water bodies, which is generally negligble but this is dependent on context of users area of interest and research question. Missing data is DEM, which often occurs over building footprints is filled using a inversed distance weighting (IDW) method.

7) Building Footprint Acquisition and Rasterization - Light attenuation to a certain point can be largely affect by the typology of surrounding objects. In an urban setting shade objections are nearly all buildings or trees. I utilize Oak Ridge Laboratory building parcel data `https://source.coop/wherobots/usa-structures` to classify shading objects as builidng or non-building.Building footprints are clipped to bounding boxes and then rasterized to match gridding systme of DEM/DSM data. This classification can then we be used to weight (user defined weight) shading objects by their type. The logic is simple, where building are generally thought to block near all incoming from a location where trees allow a certain amount of diffusion of light through their canopies. A calculation of light availbility that includes a typology weight and a version that does not include this weight are reported in final output file.

8) Light Obstruction Angle Calculations - This method overlays points over DEM and DSM rasters. From each points origin, lines are drawing in all directions for each whole degree ray. Each line calculates the distance from origin to all DSM pixels as well as difference in height between origin point (either a user defined universal value for all points, or an column in input data can be used for height value) and shading objects. Using the distance and height difference, each line is converted to a right triangle where all angle can be calculated. We rely on the theta value of each triangle as it is simultaneously sensitive to how far away a shading object is and how much taller it is than the object your input points represent. The maximum theta for each line is found across a 20m search distance (a modifiable parameter). Each input point will then have 360 associated right-triangles that can characterize the environment around them. Now user will have information in all directions about distance of shading objects, the difference height of those shading object in reference to an input point, and the typology of those shading objects.

9) Solar Position Calculations - Calculate solar azimuth and elevation at regular temporal intervals for each spatial cluster. The solar position calculations use the geographic center of each cluster as the representative location. Solar positions are subsequently compared against the directional obstruction angles of individual sample points to determine whether each point receives direct sunlight at a given timestamp.

10) Solar Availability Index (SAI)

Calculate solar availability for each sample point by comparing solar elevation with the directional obstruction angle at each eligible timestamp.

Two solar availability metrics are calculated:

    Binary SAI: proportion of valid timestamps during which direct sunlight is unobstructed.
    Weighted SAI: proportion of available sunlight accounting for partial light transmission through non-building obstructions.

Timestamps with insufficient obstruction data are excluded from the corresponding SAI calculation. Coverage statistics are retained to evaluate the completeness of each estimate. If users experience large amounts of missing data within their DSM images, users should consider gap-filling those images or ommitting consideration of input points with many invalid rays. My data supports that this was rarely an issue but this is dependent on area of interest as well as the LiDAR project being utilized.