from collections.abc import Iterator
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ais.api import create_app
from ais.clean import clean_day
from ais.derive import derive
from ais.paths import DataPaths
from ais.store.duckdb_store import DuckDBStore

from ..conftest import FIXTURE

DAY = date(2026, 9, 24)
T0 = datetime(2026, 9, 24)
FERRY = 219000099
STEP_LAT = 0.005


def report(ts: datetime, lat: float, lon: float, sog: float) -> str:
    return (
        f"{ts:%d/%m/%Y %H:%M:%S},Class A,{FERRY},{lat:.6f},{lon:.6f},Under way using engine,"
        f"0.0,{sog},0.0,0,,,ECHO,Passenger,,,,GPS,,,,AIS,,,,"
    )


def ferry_day(tmp: Path) -> Path:
    lines = FIXTURE.read_text().splitlines()[:1]
    for i in range(20):
        lines.append(report(T0 + timedelta(minutes=i), 55.0 + i * STEP_LAT, 8.0, 18.0))
    stop_lat = 55.0 + 19 * STEP_LAT
    for i in range(15):
        lines.append(report(T0 + timedelta(minutes=20 + i), stop_lat, 8.0, 0.0))
    for i in range(20):
        lat = stop_lat + (i + 1) * STEP_LAT
        lines.append(report(T0 + timedelta(minutes=35 + i), lat, 8.0, 18.0))
    out = tmp / "ferry.csv"
    out.write_text("\n".join(lines) + "\n")
    return out


@pytest.fixture
def pipeline(tmp_path: Path) -> Iterator[TestClient]:
    paths = DataPaths(tmp_path / "data")
    clean_day(ferry_day(tmp_path), DAY, paths)
    result = derive(paths)
    assert result.trips == 2
    assert result.stops == 1
    store = DuckDBStore(paths)
    with TestClient(create_app(store)) as client:
        yield client
    store.close()


WINDOW = {"start": "2026-09-24T00:00:00", "end": "2026-09-25T00:00:00"}


def test_raw_csv_to_route(pipeline: TestClient) -> None:
    route = pipeline.get(f"/vessels/{FERRY}/route", params=WINDOW).json()
    assert len(route["legs"]) == 2
    assert [s["point_count"] for s in route["stops"]] == [15]
    first, second = route["legs"]
    assert first["end_ts"] <= route["stops"][0]["start_ts"]
    assert route["stops"][0]["end_ts"] <= second["start_ts"]
    assert first["distance_m"] == pytest.approx(19 * 556, rel=0.01)


def test_search_vessel_then_fetch_its_trips(pipeline: TestClient) -> None:
    [hit] = pipeline.get("/vessels", params={"q": "echo"}).json()
    assert hit == {"mmsi": FERRY, "name": "ECHO", "callsign": None, "ship_type": "Passenger"}
    trips = pipeline.get("/trips", params={"mmsi": hit["mmsi"], **WINDOW}).json()
    assert len(trips) == 2
    geometry = pipeline.get(f"/trips/{trips[1]['trip_id']}/geometry").json()
    assert geometry["mmsi"] == FERRY
    assert geometry["geometry"]["coordinates"][0][0] == pytest.approx(8.0)


def test_track_and_snapshot_see_cleaned_positions(pipeline: TestClient) -> None:
    track = pipeline.get(
        f"/vessels/{FERRY}/track",
        params={"start": "2026-09-24T00:00:00", "end": "2026-09-24T01:00:00"},
    ).json()
    assert track["total_points"] == 55
    snap = pipeline.get(
        "/snapshot", params={"bbox": "7.5,54.5,15.5,58", "at": "2026-09-24T00:30:00"}
    ).json()
    ferry = next(i for i in snap["items"] if i["mmsi"] == FERRY)
    assert ferry["sog"] == 0.0
    assert ferry["name"] == "ECHO"


def test_stops_in_bbox(pipeline: TestClient) -> None:
    inside = pipeline.get("/stops", params={"bbox": "7.9,54.9,8.1,55.3", **WINDOW}).json()
    assert [s["mmsi"] for s in inside["items"]] == [FERRY]
    outside = pipeline.get("/stops", params={"bbox": "12,56,13,57", **WINDOW}).json()
    assert outside["items"] == []


def test_coverage_is_the_cleaned_day(pipeline: TestClient) -> None:
    assert pipeline.get("/coverage").json() == {"first_day": "2026-09-24", "last_day": "2026-09-24"}
