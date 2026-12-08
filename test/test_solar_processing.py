import json

import geopandas as gpd
import pandas as pd
import pvlib
import pytest
from pyproj import Transformer
from shapely.geometry import box

from src.solar_processing import (
    calculate_solar_positions,
    export_solar_positions,
    generate_timestamps,
)


def test_growing_season_timestamp_count_and_inclusive_endpoints():
    timestamps = generate_timestamps()

    assert len(timestamps) == 16_677
    assert str(timestamps.tz) == "America/New_York"
    assert timestamps.is_monotonic_increasing
    assert timestamps.is_unique
    assert timestamps[0] == pd.Timestamp(
        "2026-05-01 04:00",
        tz="America/New_York",
    )
    assert timestamps[-1] == pd.Timestamp(
        "2026-09-30 22:00",
        tz="America/New_York",
    )
    assert (timestamps[1] - timestamps[0]) == pd.Timedelta(minutes=10)


def test_leap_year_and_month_end_are_included():
    timestamps = generate_timestamps(
        start_year=2024,
        end_year=2024,
        start_month=2,
        end_month=2,
        start_hour=0,
        end_hour=23,
        interval_minutes=60,
        timezone="UTC",
    )

    assert len(timestamps) == 29 * 24
    assert timestamps[0] == pd.Timestamp("2024-02-01 00:00", tz="UTC")
    assert timestamps[-1] == pd.Timestamp("2024-02-29 23:00", tz="UTC")


def test_daily_end_hour_is_only_included_when_interval_reaches_it():
    timestamps = generate_timestamps(
        start_year=2026,
        end_year=2026,
        start_month=1,
        end_month=1,
        start_hour=4,
        end_hour=5,
        interval_minutes=40,
        timezone="UTC",
    )

    assert len(timestamps) == 31 * 2
    assert timestamps[0] == pd.Timestamp("2026-01-01 04:00", tz="UTC")
    assert timestamps[1] == pd.Timestamp("2026-01-01 04:40", tz="UTC")
    assert timestamps[1].hour == 4
    assert timestamps[1].minute == 40


@pytest.mark.parametrize(
    ("month", "expected_count"),
    [(3, 31 * 9 - 2), (11, 30 * 9 + 2)],
)
def test_daylight_saving_transition_preserves_valid_local_times(
    month,
    expected_count,
):
    timestamps = generate_timestamps(
        start_year=2026,
        end_year=2026,
        start_month=month,
        end_month=month,
        start_hour=0,
        end_hour=4,
        interval_minutes=30,
        timezone="America/New_York",
    )

    assert len(timestamps) == expected_count
    assert timestamps.is_unique
    assert timestamps.is_monotonic_increasing

    if month == 3:
        transition_day = timestamps[
            timestamps.strftime("%Y-%m-%d") == "2026-03-08"
        ]
        assert len(transition_day) == 7
        assert "2026-03-08 02:00" not in transition_day.strftime(
            "%Y-%m-%d %H:%M"
        )
    else:
        transition_day = timestamps[
            timestamps.strftime("%Y-%m-%d") == "2026-11-01"
        ]
        assert len(transition_day) == 11
        repeated_hour = transition_day[
            transition_day.strftime("%H") == "01"
        ]
        assert len(repeated_hour) == 4
        assert repeated_hour[0].utcoffset() != repeated_hour[-1].utcoffset()


@pytest.mark.parametrize(
    "parameters",
    [
        {"start_year": 2027, "end_year": 2026},
        {"start_month": 10, "end_month": 5},
        {"start_hour": 23, "end_hour": 4},
        {"interval_minutes": 0},
        {"interval_minutes": 1.5},
        {"start_month": 13},
        {"timezone": "not/a-timezone"},
    ],
)
def test_invalid_temporal_parameters_raise_informative_errors(parameters):
    with pytest.raises(ValueError):
        generate_timestamps(**parameters)


def test_cluster_solar_positions_use_projected_bbox_centers_and_geometric_elevation():
    timestamps = pd.DatetimeIndex(
        ["2026-06-21 12:00", "2026-06-21 12:10"],
        tz="America/New_York",
        name="timestamp",
    )
    cluster_bboxes = gpd.GeoDataFrame(
        {"cluster": [2, 0]},
        geometry=[
            box(330_000, 4_690_000, 334_000, 4_694_000),
            box(271_000, 4_710_000, 275_000, 4_714_000),
        ],
        crs="EPSG:32619",
    )

    azimuth, elevation, locations = calculate_solar_positions(
        timestamps,
        cluster_bboxes,
    )

    assert azimuth.index.equals(elevation.index)
    assert azimuth.index.equals(timestamps)
    assert azimuth.columns.tolist() == ["cluster2", "cluster0"]
    assert elevation.columns.tolist() == azimuth.columns.tolist()
    assert azimuth.shape == elevation.shape == (2, 2)
    assert all(dtype == "float32" for dtype in azimuth.dtypes)
    assert all(dtype == "float32" for dtype in elevation.dtypes)
    assert locations["cluster_id"].tolist() == [2, 0]

    first_location = locations.iloc[0]
    assert first_location["projected_x"] == 332_000
    assert first_location["projected_y"] == 4_692_000
    transformer = Transformer.from_crs(
        "EPSG:32619",
        "EPSG:4326",
        always_xy=True,
    )
    expected_longitude, expected_latitude = transformer.transform(
        332_000,
        4_692_000,
    )
    assert first_location["longitude"] == pytest.approx(expected_longitude)
    assert first_location["latitude"] == pytest.approx(expected_latitude)

    expected_position = pvlib.solarposition.get_solarposition(
        time=timestamps,
        latitude=expected_latitude,
        longitude=expected_longitude,
    )
    azimuth_native = expected_position["azimuth"].to_numpy()
    elevation_native = expected_position["elevation"].to_numpy()
    assert max(
        abs(azimuth["cluster2"].to_numpy() - azimuth_native)
    ) <= 1e-4
    assert max(
        abs(elevation["cluster2"].to_numpy() - elevation_native)
    ) <= 1e-4
    assert (
        (azimuth["cluster2"].to_numpy() + 0.5).astype(int) % 360
    ).tolist() == ((azimuth_native + 0.5).astype(int) % 360).tolist()


def test_cluster_solar_positions_reject_invalid_spatial_or_time_inputs():
    timestamps = pd.DatetimeIndex(
        ["2026-06-21 12:00"],
        tz="UTC",
    )
    cluster_bboxes = gpd.GeoDataFrame(
        {"cluster": [0]},
        geometry=[box(0, 0, 1, 1)],
        crs="EPSG:4326",
    )

    with pytest.raises(ValueError, match="projected CRS"):
        calculate_solar_positions(timestamps, cluster_bboxes)
    with pytest.raises(ValueError, match="timezone-aware"):
        calculate_solar_positions(
            pd.DatetimeIndex(["2026-06-21 12:00"]),
            cluster_bboxes,
        )


def test_solar_position_export_preserves_timezone_and_prevents_overwrite(
    tmp_path,
):
    timestamps = pd.DatetimeIndex(
        [
            "2026-11-01 00:00",
            "2026-11-01 01:00",
            "2026-11-01 01:00",
            "2026-11-01 02:00",
        ],
        name="timestamp",
    )
    timestamps = timestamps.tz_localize(
        "America/New_York",
        ambiguous=[True, True, False, False],
    )
    cluster_bboxes = gpd.GeoDataFrame(
        {"cluster": [2]},
        geometry=[box(330_000, 4_690_000, 334_000, 4_694_000)],
        crs="EPSG:32619",
    )
    azimuth, elevation, locations = calculate_solar_positions(
        timestamps,
        cluster_bboxes,
    )
    output_dir = tmp_path / "solar_position"
    parameters = {
        "start_year": 2026,
        "end_year": 2026,
        "timezone": "America/New_York",
    }

    paths = export_solar_positions(
        azimuth,
        elevation,
        locations,
        parameters,
        output_dir=output_dir,
        file_format="both",
    )

    assert set(paths) == {
        "azimuth_csv",
        "azimuth_parquet",
        "elevation_csv",
        "elevation_parquet",
        "cluster_locations",
        "metadata",
    }
    reloaded_parquet = pd.read_parquet(paths["azimuth_parquet"])
    assert reloaded_parquet.index.equals(azimuth.index)
    assert reloaded_parquet.index.tz is not None
    assert str(reloaded_parquet.index.tz) == "America/New_York"
    assert reloaded_parquet.dtypes.tolist() == ["float32"]

    reloaded_csv = pd.read_csv(paths["azimuth_csv"])
    assert reloaded_csv["timestamp"].str.contains("-04:00").any()
    assert reloaded_csv["timestamp"].str.contains("-05:00").any()
    csv_instants = pd.to_datetime(
        reloaded_csv["timestamp"],
        utc=True,
    )
    assert pd.DatetimeIndex(csv_instants).equals(
        azimuth.index.tz_convert("UTC")
    )
    assert json.loads(paths["metadata"].read_text())["temporal_parameters"] == (
        parameters
    )
    metadata = json.loads(paths["metadata"].read_text())
    assert "exploratory" in metadata["interpretation_note"]

    with pytest.raises(FileExistsError, match="Choose a new output directory"):
        export_solar_positions(
            azimuth,
            elevation,
            locations,
            {**parameters, "start_month": 6},
            output_dir=output_dir,
            file_format="both",
        )

    export_solar_positions(
        azimuth,
        elevation,
        locations,
        parameters,
        output_dir=output_dir,
        file_format="csv",
        overwrite=True,
    )
    assert not paths["azimuth_parquet"].exists()
    assert (output_dir / "solar_azimuth.csv").is_file()
