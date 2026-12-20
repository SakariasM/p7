from datetime import datetime, timedelta

import duckdb

from ais.clean import STATIC_STEP, STEPS, Step

T0 = datetime(2026, 9, 24)
Row = tuple[str, int, datetime, float, float, float | None]
OK: Row = ("Class A", 219000001, T0, 55.0, 10.0, 10.0)


def run(name: str, rows: list[Row]) -> list[tuple[object, ...]]:
    step: Step = next(s for s in STEPS if s.name == name)
    con = duckdb.connect()
    con.execute(
        "CREATE TABLE prev (mobile_type VARCHAR, mmsi BIGINT, ts TIMESTAMP, lat DOUBLE,"
        " lon DOUBLE, sog DOUBLE, cog DOUBLE, heading SMALLINT, rot DOUBLE, nav_status VARCHAR)"
    )
    con.executemany(
        "INSERT INTO prev VALUES (?, ?, ?, ?, ?, ?, NULL, NULL, NULL, NULL)",
        [list(r) for r in rows],
    )
    return con.execute(
        f"SELECT mmsi, ts, lat, lon, sog FROM ({step.sql}) ORDER BY mmsi, ts, lat"
    ).fetchall()


def test_step_order_and_actions() -> None:
    assert [(s.name, s.action) for s in STEPS] == [
        ("non_vessel", "drop"),
        ("invalid_mmsi", "drop"),
        ("invalid_position", "drop"),
        ("sog_sentinel", "null"),
        ("exact_duplicate", "drop"),
        ("conflicting_same_second", "drop"),
    ]
    assert STATIC_STEP in {s.name for s in STEPS}
    assert all("FROM prev" in s.sql for s in STEPS)


def test_non_vessel_keeps_class_a_and_b() -> None:
    rows: list[Row] = [
        OK,
        ("Class B", 219000002, T0, 55.0, 10.0, 1.0),
        ("Base Station", 219000003, T0, 55.0, 10.0, None),
        ("AtoN", 219000004, T0, 55.0, 10.0, None),
    ]
    assert [r[0] for r in run("non_vessel", rows)] == [219000001, 219000002]


def test_invalid_mmsi_bounds() -> None:
    rows: list[Row] = [
        ("Class A", mmsi, T0, 55.0, 10.0, 1.0)
        for mmsi in (199_999_999, 200_000_000, 799_999_999, 800_000_000)
    ]
    assert [r[0] for r in run("invalid_mmsi", rows)] == [200_000_000, 799_999_999]


def test_invalid_position() -> None:
    rows: list[Row] = [
        ("Class A", 219000001, T0 + timedelta(seconds=i), lat, lon, 1.0)
        for i, (lat, lon) in enumerate([(55.0, 10.0), (91.0, 10.0), (55.0, 181.0), (-90.0, 180.0)])
    ]
    assert [(r[2], r[3]) for r in run("invalid_position", rows)] == [(55.0, 10.0), (-90.0, 180.0)]


def test_sog_sentinel_nulls_but_keeps_the_row() -> None:
    rows: list[Row] = [
        ("Class A", 219000001, T0 + timedelta(seconds=i), 55.0, 10.0, sog)
        for i, sog in enumerate([102.1, 102.2, 102.3, None])
    ]
    assert [r[4] for r in run("sog_sentinel", rows)] == [102.1, None, None, None]


def test_exact_duplicates_collapse() -> None:
    other = ("Class A", 219000001, T0 + timedelta(seconds=1), 55.1, 10.0, 10.0)
    assert len(run("exact_duplicate", [OK, OK, OK, other])) == 2


def test_conflicting_same_second_drops_the_whole_group() -> None:
    clash = ("Class A", 219000001, T0, 55.5, 10.0, 10.0)
    later = ("Class A", 219000001, T0 + timedelta(seconds=1), 55.0, 10.0, 10.0)
    other_ship = ("Class A", 219000002, T0, 55.0, 10.0, 10.0)
    result = run("conflicting_same_second", [OK, clash, later, other_ship])
    assert [(r[0], r[1]) for r in result] == [(219000001, later[2]), (219000002, T0)]
