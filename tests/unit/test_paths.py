import glob
from datetime import date
from pathlib import Path

import pytest

from ais.paths import CLEAN_TABLES, DataPaths

DAY = date(2026, 9, 24)


def test_stage_directories() -> None:
    p = DataPaths(Path("root"))
    assert p.raw == Path("root/raw")
    assert p.clean == Path("root/clean")
    assert p.derived == Path("root/derived")
    assert p.duckdb_file == Path("root/ais.duckdb")


def test_raw_zip_and_partition_names() -> None:
    p = DataPaths(Path("root"))
    assert p.raw_zip(DAY) == Path("root/raw/aisdk-2026-09-24.zip")
    assert p.partition("vessels", DAY) == Path("root/clean/vessels/date=2026-09-24")


def test_glob_finds_only_its_own_table(tmp_path: Path) -> None:
    p = DataPaths(tmp_path)
    for table in CLEAN_TABLES:
        d = p.partition(table, DAY)
        d.mkdir(parents=True)
        (d / "part.parquet").touch()
    found = [Path(f) for f in glob.glob(p.glob("positions"))]
    assert found == [p.partition("positions", DAY) / "part.parquet"]


def test_from_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AIS_DATA_DIR", str(tmp_path))
    assert DataPaths.from_env().root == tmp_path
    monkeypatch.delenv("AIS_DATA_DIR")
    assert DataPaths.from_env().root == Path("data")
