import duckdb
import pytest

from ais.limits import apply_limits


def _setting(con: duckdb.DuckDBPyConnection, name: str) -> object:
    row = con.execute("SELECT current_setting(?)", [name]).fetchone()
    assert row is not None
    return row[0]


def test_unset_leaves_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AIS_THREADS", raising=False)
    monkeypatch.delenv("AIS_MEMORY_LIMIT", raising=False)
    con = duckdb.connect()
    before = (_setting(con, "threads"), _setting(con, "memory_limit"))
    apply_limits(con)
    assert (_setting(con, "threads"), _setting(con, "memory_limit")) == before


def test_env_sets_threads_and_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AIS_THREADS", "1")
    monkeypatch.setenv("AIS_MEMORY_LIMIT", "256MB")
    con = duckdb.connect()
    before = _setting(con, "memory_limit")
    apply_limits(con)
    assert _setting(con, "threads") == 1
    assert _setting(con, "memory_limit") != before


def test_threads_must_be_an_integer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AIS_THREADS", "1; DROP TABLE x")
    with pytest.raises(ValueError):
        apply_limits(duckdb.connect())
