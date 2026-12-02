import duckdb
import pytest

from ais.derive import MACROS, mmsi_chunks


def test_chunks_cover_every_vessel_once() -> None:
    counts = [(m, 3) for m in range(1, 11)]
    chunks = mmsi_chunks(counts, 7)
    assert chunks == [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10)]


def test_chunk_fills_up_to_exactly_the_limit() -> None:
    assert mmsi_chunks([(1, 4), (2, 4), (3, 1)], 8) == [(1, 2), (3, 3)]


def test_oversized_vessel_gets_its_own_chunk() -> None:
    assert mmsi_chunks([(1, 1), (2, 50), (3, 1)], 10) == [(1, 1), (2, 2), (3, 3)]
    assert mmsi_chunks([(7, 50)], 10) == [(7, 7)]


@pytest.mark.parametrize(
    ("a", "b", "metres"),
    [
        ((55.0, 10.0), (55.0, 10.0), 0.0),
        ((55.0, 10.0), (56.0, 10.0), 111_195.0),
        ((0.0, 0.0), (0.0, 1.0), 111_195.0),
        ((55.0, 10.0), (55.0, 11.0), 63_780.0),
    ],
)
def test_haversine(a: tuple[float, float], b: tuple[float, float], metres: float) -> None:
    con = duckdb.connect()
    con.execute(MACROS)
    row = con.execute("SELECT haversine_m(?, ?, ?, ?)", [*a, *b]).fetchone()
    assert row is not None
    assert row[0] == pytest.approx(metres, abs=50)
