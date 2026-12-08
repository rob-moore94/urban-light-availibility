"""Solar timestamp and position processing utilities."""

import json
from numbers import Integral, Real
from pathlib import Path
from zoneinfo import ZoneInfoNotFoundError

import geopandas as gpd
import numpy as np
import pandas as pd
import pvlib
from pyproj import CRS, Proj, Transformer


def _validate_integer(name, value, minimum, maximum):
    """Validate an integer parameter without accepting booleans."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    if value < minimum or (maximum is not None and value > maximum):
        if maximum is None:
            raise ValueError(f"{name} must be at least {minimum}")
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return int(value)


def generate_timestamps(
    start_year=2026,
    end_year=2026,
    start_month=5,
    end_month=9,
    start_hour=4,
    end_hour=22,
    interval_minutes=10,
    timezone="America/New_York",
):
    """
    Generate timezone-aware timestamps for a daily window across whole months.

    Both endpoint months and every calendar day between them are included.
    Each day's range starts at ``start_hour`` and advances by the requested
    interval. The ending hour is included only when it falls on that interval.
    Timezone-aware daily ranges skip nonexistent spring-forward times and keep
    both occurrences of repeated fall-back times as distinct instants.
    Nonexistent daily endpoints are shifted forward to the first valid time;
    ambiguous start and end endpoints use the earlier and later occurrence,
    respectively.

    Parameters
    ----------
    start_year, end_year : int
        First and last years in the analysis period, inclusive.
    start_month, end_month : int
        First and last months in the analysis period, inclusive. For a period
        spanning years, all intervening months are included.
    start_hour, end_hour : int
        Inclusive daily window endpoints in local 24-hour time.
    interval_minutes : int
        Positive number of minutes between samples, anchored at start_hour.
    timezone : str
        Timezone name recognized by pandas, such as ``America/New_York``.

    Returns
    -------
    pandas.DatetimeIndex
        Chronologically ordered, unique timestamps with the requested
        timezone.

    Raises
    ------
    ValueError
        If a parameter is invalid, the date range is reversed, or the
        timezone cannot be recognized.
    """
    start_year = _validate_integer("start_year", start_year, 1678, 2261)
    end_year = _validate_integer("end_year", end_year, 1678, 2261)
    start_month = _validate_integer("start_month", start_month, 1, 12)
    end_month = _validate_integer("end_month", end_month, 1, 12)
    start_hour = _validate_integer("start_hour", start_hour, 0, 23)
    end_hour = _validate_integer("end_hour", end_hour, 0, 23)
    interval_minutes = _validate_integer(
        "interval_minutes",
        interval_minutes,
        1,
        None,
    )

    if (start_year, start_month) > (end_year, end_month):
        raise ValueError("The start year and month must not follow the end")
    if start_hour > end_hour:
        raise ValueError("start_hour must not be later than end_hour")
    if not isinstance(timezone, str) or not timezone.strip():
        raise ValueError("timezone must be a non-empty timezone name")

    try:
        first_day = pd.Timestamp(
            year=start_year,
            month=start_month,
            day=1,
        )
        last_day = (
            pd.Timestamp(year=end_year, month=end_month, day=1)
            + pd.offsets.MonthEnd(0)
        )
        days = pd.date_range(first_day, last_day, freq="D")
        daily_ranges = []

        for day in days:
            local_start = day + pd.Timedelta(hours=start_hour)
            local_end = day + pd.Timedelta(hours=end_hour)
            local_start = local_start.tz_localize(
                timezone,
                ambiguous=True,
                nonexistent="shift_forward",
            )
            local_end = local_end.tz_localize(
                timezone,
                ambiguous=False,
                nonexistent="shift_forward",
            )
            daily_ranges.append(
                pd.date_range(
                    start=local_start,
                    end=local_end,
                    freq=pd.Timedelta(minutes=interval_minutes),
                )
            )
    except (
        TypeError,
        ValueError,
        OverflowError,
        ZoneInfoNotFoundError,
    ) as exc:
        raise ValueError(
            f"Could not generate timestamps for timezone {timezone!r}: {exc}"
        ) from exc

    if not daily_ranges:
        return pd.DatetimeIndex([], tz=timezone, name="timestamp")

    timestamps = daily_ranges[0]
    for daily_range in daily_ranges[1:]:
        timestamps = timestamps.append(daily_range)

    timestamps = timestamps.sort_values().drop_duplicates()
    timestamps.name = "timestamp"
    return timestamps


def calculate_solar_positions(
    timestamps,
    cluster_bboxes,
    cluster_column="cluster",
):
    """
    Calculate cluster-center solar azimuth and geometric elevation.

    The center of each existing cluster bounding box is calculated in the
    bounding-box CRS and transformed to EPSG:4326. ``pvlib`` receives the full
    timestamp index in one call per cluster. The geometric ``elevation``
    output is retained; apparent elevation is not used.

    Parameters
    ----------
    timestamps : pandas.DatetimeIndex
        Non-empty, unique, chronologically ordered, timezone-aware timestamps.
    cluster_bboxes : geopandas.GeoDataFrame
        Existing cluster bounding boxes in a defined projected CRS.
    cluster_column : str, default "cluster"
        Column containing stable cluster identifiers.

    Returns
    -------
    tuple
        ``(azimuth, elevation, cluster_locations)``. Azimuth and elevation
        are wide DataFrames with identical timestamp indexes and
        ``cluster<ID>`` columns. Values are stored as Float32. The locations
        DataFrame records each identifier, projected center coordinates,
        EPSG:4326 longitude and latitude, and source CRS.

    Raises
    ------
    TypeError
        If the input timestamps or bounding boxes have the wrong type.
    ValueError
        If timestamps or cluster data are missing, invalid, or unordered.
    """
    if not isinstance(timestamps, pd.DatetimeIndex):
        raise TypeError("timestamps must be a pandas DatetimeIndex")
    if timestamps.empty:
        raise ValueError("timestamps must contain at least one value")
    if timestamps.tz is None:
        raise ValueError("timestamps must be timezone-aware")
    if timestamps.hasnans:
        raise ValueError("timestamps cannot contain NaT values")
    if not timestamps.is_monotonic_increasing:
        raise ValueError("timestamps must be in chronological order")
    if not timestamps.is_unique:
        raise ValueError("timestamps must not contain duplicates")

    if not isinstance(cluster_bboxes, gpd.GeoDataFrame):
        raise TypeError("cluster_bboxes must be a GeoDataFrame")
    if cluster_bboxes.empty:
        raise ValueError("cluster_bboxes must contain at least one cluster")
    if cluster_bboxes.crs is None:
        raise ValueError("cluster_bboxes must have a defined CRS")
    if cluster_column not in cluster_bboxes.columns:
        raise ValueError(
            f"cluster_bboxes must contain {cluster_column!r}"
        )
    if cluster_bboxes[cluster_column].isna().any():
        raise ValueError("Cluster identifiers cannot be missing")
    if cluster_bboxes[cluster_column].duplicated().any():
        raise ValueError("Cluster identifiers must be unique")

    source_crs = CRS.from_user_input(cluster_bboxes.crs)
    if not source_crs.is_projected:
        raise ValueError("cluster_bboxes must use a projected CRS")
    transformer = Transformer.from_crs(
        source_crs,
        "EPSG:4326",
        always_xy=True,
    )

    azimuth_columns = {}
    elevation_columns = {}
    location_rows = []
    for _, row in cluster_bboxes.iterrows():
        cluster_id = row[cluster_column]
        geometry = row.geometry
        if geometry is None or geometry.is_empty:
            raise ValueError(
                f"Cluster {cluster_id!r} has an empty bounding geometry"
            )
        min_x, min_y, max_x, max_y = geometry.bounds
        if min_x >= max_x or min_y >= max_y:
            raise ValueError(
                f"Cluster {cluster_id!r} has an invalid bounding extent"
            )

        center_x = (min_x + max_x) / 2
        center_y = (min_y + max_y) / 2
        longitude, latitude = transformer.transform(center_x, center_y)
        if not (-180 <= longitude <= 180 and -90 <= latitude <= 90):
            raise ValueError(
                f"Cluster {cluster_id!r} center could not be transformed "
                "to valid longitude and latitude"
            )

        solar_position = pvlib.solarposition.get_solarposition(
            time=timestamps,
            latitude=latitude,
            longitude=longitude,
            method="nrel_numpy",
        )
        column_name = f"cluster{cluster_id}"
        if column_name in azimuth_columns:
            raise ValueError(
                "Cluster identifiers produce duplicate output column "
                f"{column_name!r}"
            )
        azimuth_columns[column_name] = solar_position["azimuth"].astype(
            "float32"
        )
        elevation_columns[column_name] = solar_position["elevation"].astype(
            "float32"
        )
        location_rows.append({
            "cluster_id": cluster_id,
            "projected_x": center_x,
            "projected_y": center_y,
            "longitude": longitude,
            "latitude": latitude,
            "projected_crs": source_crs.to_string(),
        })

    azimuth = pd.DataFrame(azimuth_columns, index=timestamps.copy())
    elevation = pd.DataFrame(elevation_columns, index=timestamps.copy())
    azimuth.index.name = "timestamp"
    elevation.index.name = "timestamp"
    cluster_locations = pd.DataFrame(location_rows)
    return azimuth, elevation, cluster_locations


def export_solar_positions(
    azimuth,
    elevation,
    cluster_locations,
    temporal_parameters,
    output_dir="output_data/solar_position",
    file_format="parquet",
    overwrite=False,
):
    """
    Export matching wide solar-position tables and reproducibility metadata.

    CSV timestamps are written as ISO-formatted local timestamps with their
    UTC offsets. Parquet preserves the timezone name on its DatetimeIndex.
    The metadata JSON records that timezone along with all supplied temporal
    parameters and the representative cluster coordinates.

    Existing solar-position outputs are protected from accidental replacement.
    Set ``overwrite=True`` to replace the named outputs; when doing so, stale
    CSV or Parquet tables from the other format are removed.

    Parameters
    ----------
    azimuth, elevation : pandas.DataFrame
        Matching wide tables returned by :func:`calculate_solar_positions`.
    cluster_locations : pandas.DataFrame
        Cluster center metadata returned by :func:`calculate_solar_positions`.
    temporal_parameters : dict
        Parameters used to create the timestamp index.
    output_dir : str or Path, default "output_data/solar_position"
        Directory for the tables, locations CSV, and metadata JSON.
    file_format : {"csv", "parquet", "both"}, default "parquet"
        Table format(s) to write. Cluster locations remain CSV.
    overwrite : bool, default False
        Allow replacement of existing solar-position outputs.

    Returns
    -------
    dict
        Paths to all exported files, keyed by output role.

    Raises
    ------
    TypeError
        If an input table or metadata object has the wrong type.
    ValueError
        If the tables do not have matching timestamps or cluster columns.
    FileExistsError
        If output files already exist and ``overwrite`` is false.
    """
    if not isinstance(azimuth, pd.DataFrame) or not isinstance(
        elevation,
        pd.DataFrame,
    ):
        raise TypeError("azimuth and elevation must be pandas DataFrames")
    if not isinstance(cluster_locations, pd.DataFrame):
        raise TypeError("cluster_locations must be a pandas DataFrame")
    if not isinstance(temporal_parameters, dict):
        raise TypeError("temporal_parameters must be a dictionary")
    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be a boolean")
    if not isinstance(file_format, str) or file_format not in {
        "csv",
        "parquet",
        "both",
    }:
        raise ValueError("file_format must be 'csv', 'parquet', or 'both'")
    if azimuth.empty or elevation.empty:
        raise ValueError("Solar position tables must not be empty")
    if not isinstance(azimuth.index, pd.DatetimeIndex):
        raise TypeError("Solar position tables must use a DatetimeIndex")
    if not azimuth.index.equals(elevation.index):
        raise ValueError("Azimuth and elevation timestamps must match exactly")
    if azimuth.index.tz is None:
        raise ValueError("Solar position timestamps must be timezone-aware")
    if azimuth.columns.tolist() != elevation.columns.tolist():
        raise ValueError("Azimuth and elevation cluster columns must match")
    if "cluster_id" not in cluster_locations.columns:
        raise ValueError("cluster_locations must contain 'cluster_id'")
    expected_cluster_ids = [
        column.removeprefix("cluster")
        for column in azimuth.columns
    ]
    actual_cluster_ids = cluster_locations["cluster_id"].astype(str).tolist()
    if expected_cluster_ids != actual_cluster_ids:
        raise ValueError(
            "cluster_locations must follow the solar table cluster columns"
        )

    formats = ["csv", "parquet"] if file_format == "both" else [file_format]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_table_paths = {
        output_dir / f"solar_{name}.{extension}"
        for name in ("azimuth", "elevation")
        for extension in ("csv", "parquet")
    }
    fixed_paths = {
        output_dir / "cluster_solar_locations.csv",
        output_dir / "solar_position_metadata.json",
    }
    existing_paths = [
        path for path in all_table_paths | fixed_paths if path.exists()
    ]
    if existing_paths and not overwrite:
        existing_names = ", ".join(sorted(path.name for path in existing_paths))
        raise FileExistsError(
            f"Solar-position outputs already exist: {existing_names}. "
            "Choose a new output directory or set overwrite=True."
        )

    selected_paths = {
        output_dir / f"solar_{name}.{extension}"
        for name in ("azimuth", "elevation")
        for extension in formats
    }
    if overwrite:
        for stale_path in all_table_paths - selected_paths:
            stale_path.unlink(missing_ok=True)

    exported_paths = {}
    for role, table in (("azimuth", azimuth), ("elevation", elevation)):
        for extension in formats:
            path = output_dir / f"solar_{role}.{extension}"
            if extension == "csv":
                table.to_csv(path, index_label="timestamp")
            else:
                table.astype("float32").to_parquet(path, index=True)
            exported_paths[f"{role}_{extension}"] = path

    location_path = output_dir / "cluster_solar_locations.csv"
    cluster_locations.to_csv(location_path, index=False)
    exported_paths["cluster_locations"] = location_path

    metadata = {
        "temporal_parameters": temporal_parameters,
        "timezone": str(azimuth.index.tz),
        "solar_position_method": (
            "pvlib.solarposition.get_solarposition, method=nrel_numpy"
        ),
        "representative_location_method": (
            "Midpoint of the existing projected cluster bounding-box extent, "
            "transformed to EPSG:4326."
        ),
        "interpretation_note": (
            "Cluster-center positions are exploratory. Do not assume "
            "point-level equivalence without spatial variability assessment."
        ),
        "azimuth_convention": (
            "Degrees clockwise from true north; 0=north, 90=east, "
            "180=south, 270=west."
        ),
        "elevation_convention": (
            "Geometric solar elevation in degrees above the horizontal; "
            "apparent elevation is not used."
        ),
        "storage_precision": "Float32",
        "number_of_timestamps": len(azimuth),
        "number_of_clusters": len(azimuth.columns),
        "table_dimensions": {
            "rows": len(azimuth),
            "columns": len(azimuth.columns),
        },
        "cluster_locations": cluster_locations.to_dict(orient="records"),
        "file_format": file_format,
    }
    metadata_path = output_dir / "solar_position_metadata.json"
    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=2,
            default=lambda value: (
                value.item()
                if hasattr(value, "item")
                else str(value)
            ),
        )
        + "\n",
        encoding="utf-8",
    )
    exported_paths["metadata"] = metadata_path
    return exported_paths


def calculate_solar_availability_index(
    points_gdf,
    classified_obstructions,
    solar_azimuth,
    solar_elevation,
    cluster_bboxes,
    cluster_locations,
    obstruction_north_correction_degrees,
    point_id_column="id",
    cluster_column="cluster",
    solar_elevation_threshold_deg=20.0,
    non_building_shade_weight=0.5,
    detail_point_ids=None,
    export_results=False,
    output_dir="output_data/solar_availability",
    file_format="parquet",
    overwrite=False,
):
    """
    Calculate weighted and binary Solar Availability Index values per point.

    Cluster-center solar positions are combined with each point's existing
    360-direction obstruction records. True solar azimuth is converted to the
    point's projected-grid bearing using local meridian convergence, then
    rounded to the nearest degree with half-degree values rounded upward.
    The supplied north correction is the correction already used to create
    the obstruction directions; it is applied once to this lookup.

    Only timestamps with geometric elevation above the horizon and at least
    ``solar_elevation_threshold_deg`` are eligible. A direction with complete
    obstruction raster coverage is valid for both scores when its angle is
    valid. Partial or missing obstruction coverage is excluded from both
    denominators. A valid shaded direction with unknown obstruction type
    contributes 0 to the binary score and is omitted from the weighted score.
    Lit directions contribute 1 to both scores, regardless of type. A shaded
    building direction contributes 0 to the weighted score, and a shaded
    non-building direction contributes ``non_building_shade_weight``.

    Parameters
    ----------
    points_gdf : geopandas.GeoDataFrame
        Original point layer. Each point must have a unique identifier and a
        defined CRS. When ``cluster_column`` is present, its cluster
        assignments are reused; otherwise existing bounding boxes assign
        points by unique containment.
    classified_obstructions : pandas.DataFrame
        Directional output from :func:`classify_obstruction_types`. A point
        must have one record for each azimuth from 0 through 359 to be used.
    solar_azimuth, solar_elevation : pandas.DataFrame
        Matching wide solar-position tables indexed by timezone-aware
        timestamps, with one ``cluster<ID>`` column per cluster.
    cluster_bboxes : geopandas.GeoDataFrame
        Existing projected cluster bounding boxes used for point assignment.
    cluster_locations : pandas.DataFrame
        Cluster location metadata from :func:`calculate_solar_positions`;
        ``projected_crs`` supplies the grid CRS for each cluster.
    obstruction_north_correction_degrees : float
        The correction used when the obstruction directions were calculated.
        Provide it explicitly so solar azimuths are not compared against
        directions produced with an assumed correction.
    point_id_column : str, default "id"
        Unique point identifier column in ``points_gdf``.
    cluster_column : str, default "cluster"
        Existing cluster assignment column to reuse when present.
    solar_elevation_threshold_deg : float, default 20.0
        Minimum geometric solar elevation in degrees. The sun must also be
        strictly above the horizon.
    non_building_shade_weight : float, default 0.5
        Weighted-score value for shaded directions classified as
        ``non_building``. Must be between zero and one, inclusive.
    detail_point_ids : iterable, optional
        Point identifiers for which to return timestamp-level classifications.
        Details are never generated for other points.
    export_results : bool, default False
        Export the point summary, optional selected-point details, and
        metadata when true.
    output_dir : str or Path, default "output_data/solar_availability"
        Directory for optional exports.
    file_format : {"csv", "parquet", "both"}, default "parquet"
        Format(s) used for summary and optional detail tables.
    overwrite : bool, default False
        Allow replacement of existing SAI outputs.

    Returns
    -------
    tuple
        ``(summary, details, report)``. ``summary`` is a GeoDataFrame in the
        input CRS and retains every input point. ``details`` is a DataFrame
        for selected IDs, or ``None`` when no IDs were requested. ``report``
        contains point, timestamp, coverage, and export counts.

    Raises
    ------
    TypeError
        If spatial or tabular inputs have the wrong type.
    ValueError
        If identifiers, CRS, timestamps, solar values, cluster assignments,
        or directional schemas are invalid.
    FileExistsError
        If an export target exists and ``overwrite`` is false.
    """
    if not isinstance(points_gdf, gpd.GeoDataFrame):
        raise TypeError("points_gdf must be a GeoDataFrame")
    if not isinstance(classified_obstructions, pd.DataFrame):
        raise TypeError("classified_obstructions must be a DataFrame")
    if not isinstance(solar_azimuth, pd.DataFrame) or not isinstance(
        solar_elevation,
        pd.DataFrame,
    ):
        raise TypeError("solar_azimuth and solar_elevation must be DataFrames")
    if not isinstance(cluster_bboxes, gpd.GeoDataFrame):
        raise TypeError("cluster_bboxes must be a GeoDataFrame")
    if not isinstance(cluster_locations, pd.DataFrame):
        raise TypeError("cluster_locations must be a DataFrame")
    if points_gdf.crs is None or cluster_bboxes.crs is None:
        raise ValueError("Points and cluster bounding boxes must have a CRS")
    if points_gdf.empty:
        raise ValueError("points_gdf must contain at least one point")
    if not isinstance(point_id_column, str) or point_id_column not in points_gdf:
        raise ValueError(f"Missing point identifier column: {point_id_column!r}")
    if cluster_bboxes.empty or "cluster" not in cluster_bboxes:
        raise ValueError("cluster_bboxes must contain a 'cluster' column")
    if cluster_locations.empty:
        raise ValueError("cluster_locations must not be empty")
    if not isinstance(overwrite, bool) or not isinstance(export_results, bool):
        raise TypeError("overwrite and export_results must be booleans")
    if not isinstance(file_format, str) or file_format not in {
        "csv",
        "parquet",
        "both",
    }:
        raise ValueError("file_format must be 'csv', 'parquet', or 'both'")

    def finite_parameter(name, value, minimum=None, maximum=None):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"{name} must be a finite number")
        numeric = float(value)
        if not np.isfinite(numeric):
            raise ValueError(f"{name} must be a finite number")
        if minimum is not None and numeric < minimum:
            raise ValueError(f"{name} must be at least {minimum}")
        if maximum is not None and numeric > maximum:
            raise ValueError(f"{name} must be no greater than {maximum}")
        return numeric

    north_correction = finite_parameter(
        "obstruction_north_correction_degrees",
        obstruction_north_correction_degrees,
    )
    elevation_threshold = finite_parameter(
        "solar_elevation_threshold_deg",
        solar_elevation_threshold_deg,
        minimum=0,
        maximum=90,
    )
    non_building_weight = finite_parameter(
        "non_building_shade_weight",
        non_building_shade_weight,
        minimum=0,
        maximum=1,
    )

    if not isinstance(solar_azimuth.index, pd.DatetimeIndex):
        raise TypeError("Solar position tables must use a DatetimeIndex")
    if solar_azimuth.empty or solar_elevation.empty:
        raise ValueError("Solar position tables must not be empty")
    if not solar_azimuth.index.equals(solar_elevation.index):
        raise ValueError("Azimuth and elevation timestamps must match exactly")
    timestamps = solar_azimuth.index
    if timestamps.tz is None or timestamps.hasnans:
        raise ValueError("Solar position timestamps must be timezone-aware")
    if not timestamps.is_monotonic_increasing or not timestamps.is_unique:
        raise ValueError(
            "Solar position timestamps must be ordered and unique"
        )
    if solar_azimuth.columns.tolist() != solar_elevation.columns.tolist():
        raise ValueError("Azimuth and elevation cluster columns must match")
    if not solar_azimuth.columns.is_unique:
        raise ValueError("Solar position cluster columns must be unique")

    solar_columns = {}
    for column in solar_azimuth.columns:
        if not isinstance(column, str) or not column.startswith("cluster"):
            raise ValueError(
                "Solar position columns must use the 'cluster<ID>' format"
            )
        cluster_token = column.removeprefix("cluster")
        if not cluster_token or cluster_token in solar_columns:
            raise ValueError("Solar position cluster columns are ambiguous")
        solar_columns[cluster_token] = column

    solar_values = {}
    for cluster_token, column in solar_columns.items():
        azimuth_values = pd.to_numeric(
            solar_azimuth[column],
            errors="coerce",
        ).to_numpy(dtype="float64")
        elevation_values = pd.to_numeric(
            solar_elevation[column],
            errors="coerce",
        ).to_numpy(dtype="float64")
        if (
            not np.isfinite(azimuth_values).all()
            or (azimuth_values < 0).any()
            or (azimuth_values >= 360).any()
        ):
            raise ValueError(
                f"Solar azimuth values for cluster {cluster_token} "
                "must be finite and in [0, 360)"
            )
        if (
            not np.isfinite(elevation_values).all()
            or (elevation_values < -90).any()
            or (elevation_values > 90).any()
        ):
            raise ValueError(
                f"Solar elevation values for cluster {cluster_token} "
                "must be finite and in [-90, 90]"
            )
        solar_values[cluster_token] = (
            azimuth_values,
            elevation_values,
        )

    def cluster_token(value):
        if pd.isna(value):
            return None
        if isinstance(value, Real) and float(value).is_integer():
            return str(int(value))
        return str(value)

    if "cluster_id" not in cluster_locations:
        raise ValueError("cluster_locations must contain 'cluster_id'")
    if "projected_crs" not in cluster_locations:
        raise ValueError("cluster_locations must contain 'projected_crs'")
    locations = cluster_locations.copy()
    locations["_cluster_token"] = locations["cluster_id"].map(cluster_token)
    if (
        locations["_cluster_token"].isna().any()
        or locations["_cluster_token"].duplicated().any()
    ):
        raise ValueError("Cluster location identifiers must be unique")
    location_by_cluster = locations.set_index("_cluster_token")

    boxes = cluster_bboxes.copy()
    boxes["_cluster_token"] = boxes["cluster"].map(cluster_token)
    if boxes["_cluster_token"].isna().any():
        raise ValueError("Cluster bounding-box identifiers cannot be missing")
    if boxes["_cluster_token"].duplicated().any():
        raise ValueError("Cluster bounding-box identifiers must be unique")
    box_by_cluster = boxes.set_index("_cluster_token")
    if set(box_by_cluster.index) != set(location_by_cluster.index):
        raise ValueError(
            "Cluster bounding boxes and cluster locations must contain "
            "the same identifiers"
        )
    if set(solar_columns) != set(location_by_cluster.index):
        raise ValueError(
            "Solar tables and cluster locations must contain the same "
            "cluster identifiers"
        )

    directional_required = {
        "point_id",
        "cluster_id",
        "directional_azimuth",
        "obstruction_angle_deg",
        "angle_status",
        "raster_status",
        "obstruction_type",
    }
    missing_directional_columns = (
        directional_required - set(classified_obstructions.columns)
    )
    if missing_directional_columns:
        raise ValueError(
            "classified_obstructions is missing required columns: "
            f"{sorted(missing_directional_columns)}"
        )
    if (
        classified_obstructions["point_id"].isna().any()
        or classified_obstructions["cluster_id"].isna().any()
    ):
        raise ValueError("Directional point and cluster identifiers cannot be missing")

    directional = classified_obstructions.copy()
    directional["_point_token"] = directional["point_id"].astype(str)
    directional["_cluster_token"] = directional["cluster_id"].map(
        cluster_token
    )
    numeric_azimuths = pd.to_numeric(
        directional["directional_azimuth"],
        errors="coerce",
    )
    if (
        numeric_azimuths.isna().any()
        or (numeric_azimuths % 1 != 0).any()
        or (numeric_azimuths < 0).any()
        or (numeric_azimuths > 359).any()
    ):
        raise ValueError("Directional azimuths must be integers from 0 to 359")
    directional["directional_azimuth"] = numeric_azimuths.astype("int64")
    directional["_angle"] = pd.to_numeric(
        directional["obstruction_angle_deg"],
        errors="coerce",
    )
    if (
        (directional["_angle"].dropna() < 0).any()
        | (directional["_angle"].dropna() > 90).any()
    ):
        raise ValueError("Obstruction angles must be between 0 and 90 degrees")
    valid_types = {"building", "non_building", "none", "unknown"}
    directional["_type"] = directional["obstruction_type"].astype(str)
    invalid_types = set(directional["_type"].unique()) - valid_types
    if invalid_types:
        raise ValueError(
            "Unrecognized obstruction types: "
            f"{sorted(invalid_types)}"
        )
    direction_keys = [
        "_point_token",
        "_cluster_token",
        "directional_azimuth",
    ]
    if directional.duplicated(direction_keys).any():
        raise ValueError("Directional point/cluster/azimuth keys must be unique")
    directional_groups = {
        (point_token, cluster_id): group.sort_values(
            "directional_azimuth"
        )
        for (point_token, cluster_id), group in directional.groupby(
            ["_point_token", "_cluster_token"],
            sort=False,
        )
    }
    point_groups = {}
    for point_token, cluster_id in directional_groups:
        point_groups.setdefault(point_token, set()).add(cluster_id)

    points = points_gdf.copy().reset_index(drop=True)
    if points[point_id_column].isna().any():
        raise ValueError("Point identifiers cannot be missing")
    points["_point_token"] = points[point_id_column].astype(str)
    if points["_point_token"].duplicated().any():
        raise ValueError("Point identifiers must be unique")
    if points.geometry.isna().any() or points.geometry.is_empty.any():
        raise ValueError("Point geometries cannot be missing or empty")
    if not points.geometry.geom_type.eq("Point").all():
        raise ValueError("points_gdf must contain only Point geometries")
    if not cluster_bboxes.crs.is_projected:
        raise ValueError("Cluster bounding boxes must use a projected CRS")

    points_in_bbox_crs = points.to_crs(cluster_bboxes.crs)
    bbox_geometries = {
        token: geometry
        for token, geometry in zip(
            boxes["_cluster_token"],
            boxes.geometry,
        )
    }
    assigned_clusters = []
    assignment_status = []
    has_existing_clusters = (
        isinstance(cluster_column, str) and cluster_column in points.columns
    )
    for row_index, point in points_in_bbox_crs.iterrows():
        existing_token = (
            cluster_token(points.at[row_index, cluster_column])
            if has_existing_clusters
            else None
        )
        if existing_token is not None:
            if existing_token not in bbox_geometries:
                assigned_clusters.append(existing_token)
                assignment_status.append("cluster_not_in_bounding_boxes")
            elif not bbox_geometries[existing_token].covers(point.geometry):
                assigned_clusters.append(existing_token)
                assignment_status.append("point_outside_assigned_cluster")
            else:
                assigned_clusters.append(existing_token)
                assignment_status.append("assigned")
            continue

        containing_clusters = [
            token
            for token, geometry in bbox_geometries.items()
            if geometry.covers(point.geometry)
        ]
        if len(containing_clusters) == 1:
            assigned_clusters.append(containing_clusters[0])
            assignment_status.append("assigned")
        elif not containing_clusters:
            assigned_clusters.append(None)
            assignment_status.append("no_cluster_assignment")
        else:
            assigned_clusters.append(None)
            assignment_status.append("ambiguous_cluster_assignment")

    assigned_cluster_values = [
        (
            box_by_cluster.loc[cluster_id, "cluster"]
            if cluster_id in box_by_cluster.index
            else cluster_id
        )
        for cluster_id in assigned_clusters
    ]

    convergence_by_index = {}
    for cluster_id in sorted({
        cluster_id
        for cluster_id, status in zip(assigned_clusters, assignment_status)
        if cluster_id is not None and status == "assigned"
    }):
        cluster_location = location_by_cluster.loc[cluster_id]
        cluster_crs = CRS.from_user_input(cluster_location["projected_crs"])
        if not cluster_crs.is_projected:
            raise ValueError(
                f"Cluster {cluster_id} grid CRS must be projected"
            )
        cluster_indexes = [
            index
            for index, (assigned, status) in enumerate(
                zip(assigned_clusters, assignment_status)
            )
            if assigned == cluster_id and status == "assigned"
        ]
        projected_points = points.iloc[cluster_indexes].to_crs(cluster_crs)
        transformer = Transformer.from_crs(
            cluster_crs,
            "EPSG:4326",
            always_xy=True,
        )
        projection = Proj(cluster_crs)
        for index, point_geometry in zip(
            cluster_indexes,
            projected_points.geometry,
        ):
            longitude, latitude = transformer.transform(
                point_geometry.x,
                point_geometry.y,
            )
            convergence_by_index[index] = float(
                projection.get_factors(longitude, latitude).meridian_convergence
            )

    detail_ids = None
    if detail_point_ids is not None:
        if isinstance(detail_point_ids, (str, bytes)):
            raise TypeError("detail_point_ids must be an iterable of IDs")
        detail_ids = {str(value) for value in detail_point_ids}
        unknown_detail_ids = detail_ids - set(points["_point_token"])
        if unknown_detail_ids:
            raise ValueError(
                "Requested detail point IDs are not in points_gdf: "
                f"{sorted(unknown_detail_ids)}"
            )
        if not detail_ids:
            detail_ids = None

    metric_defaults = {
        "eligible_timestamp_count": 0,
        "binary_denominator_timestamp_count": 0,
        "weighted_denominator_timestamp_count": 0,
        "partial_coverage_timestamp_count": 0,
        "other_invalid_timestamp_count": 0,
        "unknown_type_shaded_timestamp_count": 0,
        "binary_lit_timestamp_count": 0,
        "binary_shaded_timestamp_count": 0,
        "weighted_lit_timestamp_count": 0,
        "weighted_building_shaded_timestamp_count": 0,
        "weighted_non_building_shaded_timestamp_count": 0,
        "sai_binary": np.nan,
        "sai_weighted": np.nan,
        "binary_coverage_fraction": np.nan,
        "weighted_coverage_fraction": np.nan,
        "grid_meridian_convergence_deg": np.nan,
        "sai_status": "",
    }
    metric_rows = []
    detail_frames = []
    for index, point in points.iterrows():
        cluster_id = assigned_clusters[index]
        status = assignment_status[index]
        metrics = metric_defaults.copy()
        detail_base = None
        if status != "assigned":
            metrics["sai_status"] = status
        elif cluster_id not in solar_values:
            metrics["sai_status"] = "missing_solar_cluster"
        else:
            azimuth_values, elevation_values = solar_values[cluster_id]
            eligible = (
                (elevation_values > 0)
                & (elevation_values >= elevation_threshold)
            )
            eligible_count = int(eligible.sum())
            metrics["eligible_timestamp_count"] = eligible_count
            metrics["grid_meridian_convergence_deg"] = (
                convergence_by_index[index]
            )
            bearing_values = (
                azimuth_values
                - convergence_by_index[index]
                - north_correction
            ) % 360
            direction_indexes = (
                np.floor(bearing_values + 0.5).astype("int64") % 360
            )
            direction_group = directional_groups.get(
                (point["_point_token"], cluster_id)
            )
            record_status = "valid"
            if direction_group is None:
                other_invalid = eligible_count
                metrics["other_invalid_timestamp_count"] = other_invalid
                record_status = (
                    "obstruction_cluster_mismatch"
                    if point_groups.get(point["_point_token"])
                    else "missing_obstruction_data"
                )
                valid_records = False
            else:
                present_directions = direction_group[
                    "directional_azimuth"
                ].to_numpy(dtype="int64")
                valid_records = (
                    len(present_directions) == 360
                    and np.array_equal(present_directions, np.arange(360))
                )
                if not valid_records:
                    metrics["other_invalid_timestamp_count"] = eligible_count
                    record_status = "incomplete_directional_records"

            if valid_records:
                direction_group = direction_group.set_index(
                    "directional_azimuth"
                ).reindex(range(360))
                angles = direction_group["_angle"].to_numpy(dtype="float64")
                types = direction_group["_type"].to_numpy(dtype=object)
                angle_statuses = direction_group[
                    "angle_status"
                ].astype(str).to_numpy()
                raster_statuses = direction_group[
                    "raster_status"
                ].astype(str).to_numpy()
                selected_angles = angles[direction_indexes]
                selected_types = types[direction_indexes]
                selected_angle_statuses = angle_statuses[direction_indexes]
                selected_raster_statuses = raster_statuses[direction_indexes]
                valid_angle = (
                    (selected_raster_statuses == "complete")
                    & np.isfinite(selected_angles)
                    & (
                        (
                            (selected_angle_statuses == "unobstructed")
                            & (selected_angles == 0)
                        )
                        | (
                            (selected_angle_statuses == "obstruction")
                            & (selected_angles > 0)
                        )
                    )
                )
                analysis_valid = eligible & valid_angle
                partial_coverage = eligible & (
                    selected_raster_statuses == "partial_missing"
                )
                other_invalid = eligible & ~valid_angle & ~partial_coverage
                sunlit = analysis_valid & (
                    elevation_values > selected_angles
                )
                shaded = analysis_valid & ~sunlit
                unknown_shaded = shaded & (selected_types == "unknown")
                building_shaded = shaded & (selected_types == "building")
                non_building_shaded = shaded & (
                    selected_types == "non_building"
                )
                weighted_valid = analysis_valid & (
                    sunlit
                    | (selected_types == "building")
                    | (selected_types == "non_building")
                    | (selected_types == "none")
                )
                binary_denominator = int(analysis_valid.sum())
                weighted_denominator = int(weighted_valid.sum())
                binary_lit_count = int(sunlit.sum())
                binary_shaded_count = int(shaded.sum())
                weighted_total = (
                    binary_lit_count
                    + int(building_shaded.sum()) * 0
                    + int(non_building_shaded.sum()) * non_building_weight
                )
                metrics.update({
                    "binary_denominator_timestamp_count": (
                        binary_denominator
                    ),
                    "weighted_denominator_timestamp_count": (
                        weighted_denominator
                    ),
                    "partial_coverage_timestamp_count": int(
                        partial_coverage.sum()
                    ),
                    "other_invalid_timestamp_count": int(
                        other_invalid.sum()
                    ),
                    "unknown_type_shaded_timestamp_count": int(
                        unknown_shaded.sum()
                    ),
                    "binary_lit_timestamp_count": binary_lit_count,
                    "binary_shaded_timestamp_count": binary_shaded_count,
                    "weighted_lit_timestamp_count": binary_lit_count,
                    "weighted_building_shaded_timestamp_count": int(
                        building_shaded.sum()
                    ),
                    "weighted_non_building_shaded_timestamp_count": int(
                        non_building_shaded.sum()
                    ),
                    "sai_binary": (
                        binary_lit_count / binary_denominator
                        if binary_denominator
                        else np.nan
                    ),
                    "sai_weighted": (
                        weighted_total / weighted_denominator
                        if weighted_denominator
                        else np.nan
                    ),
                    "binary_coverage_fraction": (
                        binary_denominator / eligible_count
                        if eligible_count
                        else np.nan
                    ),
                    "weighted_coverage_fraction": (
                        weighted_denominator / eligible_count
                        if eligible_count
                        else np.nan
                    ),
                })
                if binary_denominator == 0:
                    metrics["sai_status"] = "no_valid_observations"
                elif metrics["partial_coverage_timestamp_count"] and (
                    metrics["unknown_type_shaded_timestamp_count"]
                ):
                    metrics["sai_status"] = (
                        "partial_coverage_and_unknown_obstruction_types"
                    )
                elif metrics["partial_coverage_timestamp_count"]:
                    metrics["sai_status"] = "partial_obstruction_coverage"
                elif metrics["unknown_type_shaded_timestamp_count"]:
                    metrics["sai_status"] = "unknown_obstruction_types"
                else:
                    metrics["sai_status"] = "complete"
            else:
                metrics["sai_status"] = record_status

            if detail_ids is not None and point["_point_token"] in detail_ids:
                detail_base = {
                    "timestamp": timestamps,
                    "point_id": point[point_id_column],
                    "sai_cluster_id": assigned_cluster_values[index],
                    "solar_azimuth_deg": azimuth_values,
                    "solar_elevation_deg": elevation_values,
                    "solar_eligible": eligible,
                    "obstruction_grid_azimuth": direction_indexes,
                }
                if valid_records:
                    detail_base.update({
                        "obstruction_angle_deg": selected_angles,
                        "obstruction_type": selected_types,
                        "angle_status": selected_angle_statuses,
                        "raster_status": selected_raster_statuses,
                        "analysis_status": np.where(
                            ~eligible,
                            "ineligible_solar_elevation",
                            np.where(
                                ~analysis_valid,
                                np.where(
                                    partial_coverage,
                                    "partial_obstruction_coverage",
                                    "missing_or_invalid_obstruction",
                                ),
                                np.where(
                                    unknown_shaded,
                                    "unknown_type_shaded",
                                    "valid_obstruction",
                                ),
                            ),
                        ),
                        "binary_availability": np.where(
                            analysis_valid,
                            sunlit.astype("float64"),
                            np.nan,
                        ),
                        "weighted_availability": np.where(
                            weighted_valid,
                            (
                                sunlit.astype("float64")
                                + non_building_shaded.astype("float64")
                                * (non_building_weight - 0)
                            ),
                            np.nan,
                        ),
                    })
                else:
                    detail_base.update({
                        "obstruction_angle_deg": np.nan,
                        "obstruction_type": "unknown",
                        "angle_status": "missing_or_invalid_obstruction",
                        "raster_status": "missing_or_invalid_obstruction",
                        "analysis_status": np.where(
                            eligible,
                            record_status,
                            "ineligible_solar_elevation",
                        ),
                        "binary_availability": np.nan,
                        "weighted_availability": np.nan,
                    })
        if (
            detail_ids is not None
            and point["_point_token"] in detail_ids
            and detail_base is not None
        ):
            detail_frames.append(pd.DataFrame(detail_base))
        metric_rows.append(metrics)

    summary = points.drop(columns=["_point_token"]).copy()
    summary = summary.reset_index(drop=True)
    for column in metric_defaults:
        summary[column] = [row[column] for row in metric_rows]
    summary["sai_cluster_id"] = assigned_cluster_values

    details = (
        pd.concat(detail_frames, ignore_index=True)
        if detail_frames
        else (pd.DataFrame() if detail_ids is not None else None)
    )
    point_status_counts = (
        summary["sai_status"].value_counts().astype(int).to_dict()
    )
    report = {
        "input_point_count": len(summary),
        "assigned_point_count": int(
            sum(status == "assigned" for status in assignment_status)
        ),
        "unassigned_or_invalid_points": int(
            sum(status != "assigned" for status in assignment_status)
        ),
        "point_status_counts": point_status_counts,
        "timestamp_count": len(timestamps),
        "timezone": str(timestamps.tz),
        "solar_elevation_threshold_deg": elevation_threshold,
        "eligible_point_timestamp_observations": int(
            summary["eligible_timestamp_count"].sum()
        ),
        "partial_coverage_point_timestamp_observations": int(
            summary["partial_coverage_timestamp_count"].sum()
        ),
        "other_invalid_point_timestamp_observations": int(
            summary["other_invalid_timestamp_count"].sum()
        ),
        "binary_denominator_point_timestamp_observations": int(
            summary["binary_denominator_timestamp_count"].sum()
        ),
        "weighted_denominator_point_timestamp_observations": int(
            summary["weighted_denominator_timestamp_count"].sum()
        ),
        "unknown_type_shaded_point_timestamp_observations": int(
            summary["unknown_type_shaded_timestamp_count"].sum()
        ),
        "requested_detail_point_count": (
            len(detail_ids) if detail_ids is not None else 0
        ),
        "details_point_count": (
            int(details["point_id"].nunique())
            if details is not None and not details.empty
            else 0
        ),
        "exported_paths": {},
    }
    metadata = {
        "index_name": "Solar Availability Index",
        "analysis_method": (
            "Pooled arithmetic mean over eligible timestamps, with each "
            "timestamp receiving equal weight."
        ),
        "eligibility": (
            "Geometric solar elevation must be above 0 degrees and at least "
            f"{elevation_threshold} degrees."
        ),
        "binary_score": (
            "Mean of lit=1 and shaded=0 over eligible timestamps with a valid "
            "obstruction angle and complete obstruction-raster coverage."
        ),
        "weighted_score": (
            "Mean of lit=1, building-shaded=0, and non-building-shaded="
            f"{non_building_weight} over eligible timestamps with complete "
            "obstruction coverage; shaded unknown types are excluded."
        ),
        "unknown_type_handling": (
            "A valid shaded direction with an unknown building type counts "
            "as 0 in the binary score and is excluded from the weighted "
            "score. A lit direction counts as 1 in both scores."
        ),
        "incomplete_coverage_handling": (
            "A direction whose obstruction raster status is not complete, "
            "including partial_missing, is excluded from both score "
            "denominators."
        ),
        "azimuth_lookup": (
            "round-half-up((true solar azimuth - local meridian convergence "
            "- obstruction north correction) modulo 360); 359.5 degrees "
            "wraps to direction 0."
        ),
        "directional_resolution_degrees": 1,
        "directional_record_count": 360,
        "obstruction_north_correction_degrees": north_correction,
        "point_id_column": point_id_column,
        "cluster_assignment_method": (
            f"Reuse input column {cluster_column!r} where populated; otherwise "
            "require unique containment in the existing cluster bounding boxes."
            if has_existing_clusters
            else "Unique containment in the existing cluster bounding boxes."
        ),
        "solar_position_method": (
            "Existing cluster-center solar tables; results are exploratory "
            "and inherit their documented within-cluster approximation."
        ),
        "solar_elevation_threshold_deg": elevation_threshold,
        "non_building_shade_weight": non_building_weight,
        "timezone": str(timestamps.tz),
        "first_timestamp": timestamps[0].isoformat(),
        "last_timestamp": timestamps[-1].isoformat(),
        "timestamp_count": len(timestamps),
        "point_count": len(summary),
        "summary_crs": CRS.from_user_input(points.crs).to_string(),
        "cluster_locations": locations.drop(
            columns="_cluster_token",
        ).to_dict(orient="records"),
        "point_status_counts": point_status_counts,
        "coverage_counts": {
            key: report[key]
            for key in (
                "eligible_point_timestamp_observations",
                "partial_coverage_point_timestamp_observations",
                "other_invalid_point_timestamp_observations",
                "binary_denominator_point_timestamp_observations",
                "weighted_denominator_point_timestamp_observations",
                "unknown_type_shaded_point_timestamp_observations",
            )
        },
        "file_format": file_format,
    }

    if export_results:
        formats = (
            ["csv", "parquet"]
            if file_format == "both"
            else [file_format]
        )
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_paths = [
            output_dir / f"solar_availability_summary.{extension}"
            for extension in formats
        ]
        if details is not None:
            output_paths.extend(
                output_dir / f"solar_availability_details.{extension}"
                for extension in formats
            )
        metadata_path = output_dir / "solar_availability_metadata.json"
        output_paths.append(metadata_path)
        existing_paths = [path for path in output_paths if path.exists()]
        if existing_paths and not overwrite:
            existing_names = ", ".join(
                sorted(path.name for path in existing_paths)
            )
            raise FileExistsError(
                "Solar Availability outputs already exist: "
                f"{existing_names}. Choose a new directory or set "
                "overwrite=True."
            )
        exported_paths = {}
        for extension in formats:
            summary_path = (
                output_dir / f"solar_availability_summary.{extension}"
            )
            if extension == "csv":
                summary.to_csv(summary_path, index=False)
            else:
                summary.to_parquet(summary_path, index=False)
            exported_paths[f"summary_{extension}"] = str(summary_path)
            if details is not None:
                details_path = (
                    output_dir / f"solar_availability_details.{extension}"
                )
                if extension == "csv":
                    details.to_csv(details_path, index=False)
                else:
                    details.to_parquet(details_path, index=False)
                exported_paths[f"details_{extension}"] = str(details_path)
        metadata_path.write_text(
            json.dumps(
                metadata,
                indent=2,
                default=lambda value: (
                    value.item()
                    if hasattr(value, "item")
                    else str(value)
                ),
            )
            + "\n",
            encoding="utf-8",
        )
        exported_paths["metadata"] = str(metadata_path)
        report["exported_paths"] = exported_paths

    return summary, details, report
