import io
import json
import urllib.error
import urllib.request
from collections.abc import Iterator
from datetime import date, datetime, timedelta
from email.message import Message
from types import TracebackType
from typing import cast

import pytest
from fastapi.testclient import TestClient

from ais.api import (
    DEFAULT_TRACK_POINTS,
    MAX_ROUTE_LEGS,
    MAX_SNAPSHOT_ITEMS,
    MAX_STOPS_ITEMS,
    create_app,
)
from ais.models import (
    BBox,
    Coverage,
    Route,
    Snapshot,
    Stops,
    Track,
    Trip,
    TripGeometry,
    Vessel,
    VesselSummary,
)
from ais.store.base import DerivedDataMissing

A = 219000001
T0 = datetime(2026, 9, 24)
BBOX = "7.5,54.5,15.5,58"
WINDOW = {"start": "2026-09-24T00:00:00", "end": "2026-09-24T01:00:00"}


class FakeStore:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[object, ...]]] = []
        self.derived = True

    def _derived(self) -> None:
        if not self.derived:
            raise DerivedDataMissing("run `uv run ais derive`")

    def coverage(self) -> Coverage:
        self.calls.append(("coverage", ()))
        return Coverage(first_day=date(2026, 9, 23), last_day=date(2026, 9, 24))

    def vessel(self, mmsi: int) -> Vessel | None:
        self.calls.append(("vessel", (mmsi,)))
        if mmsi != A:
            return None
        return Vessel(
            mmsi=A,
            name="ALPHA",
            imo=None,
            callsign=None,
            ship_type="Cargo",
            cargo_type=None,
            mobile_type="Class A",
            length=None,
            width=None,
            draught=None,
            destination=None,
            eta=None,
            first_seen=T0,
            last_seen=T0,
        )

    def search_vessels(self, q: str, limit: int) -> list[VesselSummary]:
        self.calls.append(("search_vessels", (q, limit)))
        return [VesselSummary(mmsi=A, name="ALPHA", callsign=None, ship_type=None)]

    def track(self, mmsi: int, start: datetime, end: datetime, max_points: int) -> Track:
        self.calls.append(("track", (mmsi, start, end, max_points)))
        return Track(mmsi=mmsi, start=start, end=end, total_points=0, downsampled=False, points=[])

    def snapshot(
        self,
        bbox: BBox,
        at: datetime,
        lookback: timedelta,
        max_items: int,
        name: str | None = None,
        ship_type: str | None = None,
    ) -> Snapshot:
        self.calls.append(("snapshot", (bbox, at, lookback, max_items, name, ship_type)))
        return Snapshot(
            at=at, lookback_min=int(lookback.total_seconds() // 60), truncated=False, items=[]
        )

    def trips(self, mmsi: int, start: datetime, end: datetime) -> list[Trip]:
        self._derived()
        self.calls.append(("trips", (mmsi, start, end)))
        return []

    def trip_geometry(self, trip_id: str) -> TripGeometry | None:
        self._derived()
        self.calls.append(("trip_geometry", (trip_id,)))
        return None

    def route(self, mmsi: int, start: datetime, end: datetime, max_legs: int) -> Route:
        self._derived()
        self.calls.append(("route", (mmsi, start, end, max_legs)))
        return Route(mmsi=mmsi, start=start, end=end, truncated=False, legs=[], stops=[])

    def stops(
        self, bbox: BBox, start: datetime, end: datetime, mmsi: int | None, max_items: int
    ) -> Stops:
        self._derived()
        self.calls.append(("stops", (bbox, start, end, mmsi, max_items)))
        return Stops(truncated=False, items=[])


@pytest.fixture
def fake() -> FakeStore:
    return FakeStore()


@pytest.fixture
def client(fake: FakeStore) -> Iterator[TestClient]:
    with TestClient(create_app(fake)) as c:
        yield c


def test_health_needs_no_store() -> None:
    with TestClient(create_app(None)) as c:
        assert c.get("/health").json() == {"status": "ok"}
        r = c.get("/coverage")
        assert r.status_code == 503
        assert "no data store" in r.json()["detail"]


def test_search_default_limit(client: TestClient, fake: FakeStore) -> None:
    client.get("/vessels", params={"q": "alp"})
    assert fake.calls == [("search_vessels", ("alp", 20))]


def test_vessel_found_and_missing(client: TestClient) -> None:
    assert client.get(f"/vessels/{A}").json()["name"] == "ALPHA"
    r = client.get("/vessels/219000002")
    assert r.status_code == 404
    assert "219000002" in r.json()["detail"]


@pytest.mark.parametrize("mmsi", [199_999_999, 800_000_000])
def test_mmsi_out_of_range_never_reaches_the_store(
    client: TestClient, fake: FakeStore, mmsi: int
) -> None:
    assert client.get(f"/vessels/{mmsi}").status_code == 422
    assert fake.calls == []


def test_track_converts_to_utc_and_uses_default_points(client: TestClient, fake: FakeStore) -> None:
    client.get(
        f"/vessels/{A}/track",
        params={"start": "2026-09-24T02:00:00+02:00", "end": "2026-09-24T03:00:00+02:00"},
    )
    assert fake.calls == [("track", (A, T0, T0 + timedelta(hours=1), DEFAULT_TRACK_POINTS))]


def test_track_max_points_bounds(client: TestClient) -> None:
    assert client.get(f"/vessels/{A}/track", params={**WINDOW, "max_points": 1}).status_code == 422
    assert client.get(f"/vessels/{A}/track", params={**WINDOW, "max_points": 2}).status_code == 200


def test_snapshot_arguments(client: TestClient, fake: FakeStore) -> None:
    client.get(
        "/snapshot",
        params={
            "bbox": BBOX,
            "at": "2026-09-24T02:00:00+02:00",
            "lookback_min": 30,
            "name": "  maersk ",
            "ship_type": "Cargo",
        },
    )
    [(name, args)] = fake.calls
    assert name == "snapshot"
    assert args == (
        BBox.parse(BBOX),
        T0,
        timedelta(minutes=30),
        MAX_SNAPSHOT_ITEMS,
        "maersk",
        "Cargo",
    )


def test_snapshot_blank_name_is_no_filter(client: TestClient, fake: FakeStore) -> None:
    client.get("/snapshot", params={"bbox": BBOX, "at": "2026-09-24T00:00:00", "name": "   "})
    [(_, args)] = fake.calls
    assert args[2] == timedelta(minutes=10)
    assert args[4] is None


def test_route_and_stops_use_server_limits(client: TestClient, fake: FakeStore) -> None:
    client.get(f"/vessels/{A}/route", params=WINDOW)
    client.get("/stops", params={"bbox": BBOX, "mmsi": A, **WINDOW})
    assert fake.calls[0][1][3] == MAX_ROUTE_LEGS
    assert fake.calls[1][1][3:] == (A, MAX_STOPS_ITEMS)


def test_trips_window_is_31_days(client: TestClient) -> None:
    ok = {"mmsi": A, "start": "2026-08-24T00:00:00", "end": "2026-09-24T00:00:00"}
    assert client.get("/trips", params=ok).status_code == 200
    too_long = {**ok, "end": "2026-09-24T00:00:01"}
    assert client.get("/trips", params=too_long).status_code == 400


def test_trip_geometry_id_length(client: TestClient) -> None:
    assert client.get(f"/trips/{'x' * 64}/geometry").status_code == 404
    assert client.get(f"/trips/{'x' * 65}/geometry").status_code == 422


def test_derived_data_missing_is_503(client: TestClient, fake: FakeStore) -> None:
    fake.derived = False
    for path, params in [
        ("/trips", {"mmsi": A, **WINDOW}),
        (f"/vessels/{A}/route", WINDOW),
        ("/stops", {"bbox": BBOX, **WINDOW}),
        ("/trips/x/geometry", {}),
    ]:
        r = client.get(path, params=params)
        assert r.status_code == 503
        assert "ais derive" in r.json()["detail"]


class HarnessReply:
    def __init__(self, body: bytes) -> None:
        self.body = body

    def __enter__(self) -> "HarnessReply":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        return None

    def read(self) -> bytes:
        return self.body


def test_feedback_forwards_only_known_fields_as_strings(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list[tuple[str, dict[str, object]]] = []

    def fake_urlopen(request: urllib.request.Request, timeout: float) -> HarnessReply:
        data = request.data
        assert isinstance(data, bytes)
        sent.append((request.full_url, cast(dict[str, object], json.loads(data))))
        return HarnessReply(b'{"ok":true}')

    monkeypatch.setattr("ais.api.urllib.request.urlopen", fake_urlopen)
    r = client.post("/feedback", json={"id": 7, "verdict": "wrong", "extra": "dropped"})
    assert r.json() == {"ok": True}
    [(url, payload)] = sent
    assert url.endswith("/feedback")
    assert payload == {"id": "7", "verdict": "wrong", "note": ""}


def test_ask_without_area_sends_map_flag(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list[object] = []

    def fake_urlopen(request: urllib.request.Request, timeout: float) -> HarnessReply:
        data = request.data
        assert isinstance(data, bytes)
        sent.append(json.loads(data))
        return HarnessReply(b'{"answer":"none"}')

    monkeypatch.setattr("ais.api.urllib.request.urlopen", fake_urlopen)
    assert client.post("/ask", json={"question": "Where?"}).json() == {"answer": "none"}
    assert sent == [{"question": "Where?", "map": True}]


def test_harness_error_becomes_502(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_urlopen(request: urllib.request.Request, timeout: float) -> HarnessReply:
        raise urllib.error.HTTPError(
            request.full_url, 500, "Internal", Message(), io.BytesIO(b'{"detail":"model down"}')
        )

    monkeypatch.setattr("ais.api.urllib.request.urlopen", fake_urlopen)
    r = client.post("/ask", json={"question": "Where?"})
    assert r.status_code == 502
    assert r.json() == {"detail": "harness: model down"}


def test_harness_timeout_becomes_503(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_urlopen(request: urllib.request.Request, timeout: float) -> HarnessReply:
        raise TimeoutError("timed out")

    monkeypatch.setattr("ais.api.urllib.request.urlopen", fake_urlopen)
    r = client.post("/ask", json={"question": "Where?"})
    assert r.status_code == 503
    assert "not reachable" in r.json()["detail"]
