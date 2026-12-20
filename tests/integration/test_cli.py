from datetime import date
from pathlib import Path

import duckdb
import pytest
from typer.testing import CliRunner

from ais.cli import DEV_DAYS, app
from ais.ingest import write_processed
from ais.paths import CLEAN_TABLES, DataPaths

from ..conftest import DAY, PREV_DAY, fixture_for
from .test_derive import scenario, write_clean

runner = CliRunner()


@pytest.fixture(autouse=True)
def data_dir(paths: DataPaths, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AIS_DATA_DIR", str(paths.root))


@pytest.fixture
def fake_fetch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[date]:
    fetched: list[date] = []

    def fetch(day: date, dest: Path) -> Path:
        fetched.append(day)
        return fixture_for(day, tmp_path)

    monkeypatch.setattr("ais.cli.fetch_zip", fetch)
    return fetched


def is_clean(paths: DataPaths, day: date) -> bool:
    return all((paths.partition(t, day) / "part.parquet").exists() for t in CLEAN_TABLES)


def test_openapi_write_and_check(tmp_path: Path) -> None:
    out = tmp_path / "api" / "openapi.json"
    r = runner.invoke(app, ["openapi", "--out", str(out)])
    assert r.exit_code == 0, r.output
    assert out.exists()
    assert runner.invoke(app, ["openapi", "--out", str(out), "--check"]).exit_code == 0
    out.write_text("{}")
    assert runner.invoke(app, ["openapi", "--out", str(out), "--check"]).exit_code == 1
    missing = tmp_path / "missing.json"
    assert runner.invoke(app, ["openapi", "--out", str(missing), "--check"]).exit_code == 1


def test_process_writes_processed_parquet(
    paths: DataPaths, tmp_path: Path, fake_fetch: list[date]
) -> None:
    processed = tmp_path / "processed"
    args = ["process", DAY.isoformat(), "--processed-dir", str(processed)]
    r = runner.invoke(app, args)
    assert r.exit_code == 0, r.output
    dest = processed / f"date={DAY.isoformat()}" / "ais.parquet"
    row = duckdb.sql(f"SELECT count(*), min(date) FROM '{dest}'").fetchone()
    assert row == (27, DAY)
    assert not (tmp_path / f"mini-{DAY}.csv").exists()

    again = runner.invoke(app, args)
    assert "already processed" in again.output
    assert fake_fetch == [DAY]


def test_clean_processed_then_rerun(paths: DataPaths, tmp_path: Path) -> None:
    processed = tmp_path / "processed"
    for day in (PREV_DAY, DAY):
        write_processed(
            fixture_for(day, tmp_path), day, processed / f"date={day.isoformat()}" / "ais.parquet"
        )
    args = [
        "clean-processed",
        PREV_DAY.isoformat(),
        DAY.isoformat(),
        "--processed-dir",
        str(processed),
    ]
    r = runner.invoke(app, args)
    assert r.exit_code == 0, r.output
    assert is_clean(paths, PREV_DAY) and is_clean(paths, DAY)
    assert paths.duckdb_file.exists()
    assert "non_vessel" in r.output

    again = runner.invoke(app, [*args, "--no-build"])
    assert again.exit_code == 0
    assert again.output.count("already clean") == 2


def test_clean_processed_reports_missing_days(paths: DataPaths, tmp_path: Path) -> None:
    r = runner.invoke(
        app,
        [
            "clean-processed",
            PREV_DAY.isoformat(),
            DAY.isoformat(),
            "--processed-dir",
            str(tmp_path / "nothing"),
            "--no-build",
        ],
    )
    assert r.exit_code == 1
    assert r.output.count("no processed file, skipped") == 2
    assert not paths.duckdb_file.exists()


def test_clean_processed_rejects_reversed_range() -> None:
    args = ["clean-processed", DAY.isoformat(), PREV_DAY.isoformat(), "--no-build"]
    assert runner.invoke(app, args).exit_code == 2


def test_derive_builds_a_queryable_duckdb(paths: DataPaths) -> None:
    write_clean(paths, scenario())
    r = runner.invoke(app, ["derive"])
    assert r.exit_code == 0, r.output
    assert "trips" in r.output
    with duckdb.connect(str(paths.duckdb_file), read_only=True) as con:
        trips = con.execute("SELECT count(*) FROM trips").fetchone()
        positions = con.execute("SELECT count(*) FROM positions").fetchone()
    assert trips is not None and trips[0] > 0
    assert positions is not None and positions[0] == len(scenario())


def test_dev_cleans_the_slice_once(paths: DataPaths, fake_fetch: list[date]) -> None:
    r = runner.invoke(app, ["dev"])
    assert r.exit_code == 0, r.output
    assert all(is_clean(paths, d) for d in DEV_DAYS)
    assert (paths.derived / "trips").is_dir()
    assert fake_fetch == list(DEV_DAYS)

    again = runner.invoke(app, ["dev"])
    assert again.exit_code == 0
    assert again.output.count("already clean") == len(DEV_DAYS)
    assert fake_fetch == list(DEV_DAYS)
