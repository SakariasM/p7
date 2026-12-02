from datetime import UTC, datetime, timedelta, timezone

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from ais.api import AgentQuestion, SelectedArea, check_window, parse_bbox, to_utc_naive

T0 = datetime(2026, 9, 24)


def test_to_utc_naive() -> None:
    cest = timezone(timedelta(hours=2))
    assert to_utc_naive(datetime(2026, 9, 24, 2, tzinfo=cest)) == T0
    assert to_utc_naive(datetime(2026, 9, 24, tzinfo=UTC)) == T0
    assert to_utc_naive(T0) == T0
    assert to_utc_naive(datetime(2026, 9, 24, 2, tzinfo=cest)).tzinfo is None


def test_check_window_returns_utc_naive_bounds() -> None:
    cest = timezone(timedelta(hours=2))
    start = datetime(2026, 9, 24, 2, tzinfo=cest)
    assert check_window(start, start + timedelta(hours=1), timedelta(hours=24)) == (
        T0,
        T0 + timedelta(hours=1),
    )


def test_check_window_allows_exactly_the_maximum() -> None:
    end = T0 + timedelta(hours=24)
    assert check_window(T0, end, timedelta(hours=24)) == (T0, end)


@pytest.mark.parametrize(
    ("start", "end", "message"),
    [
        (T0, T0, "after start"),
        (T0 + timedelta(hours=1), T0, "after start"),
        (T0, T0 + timedelta(hours=24, seconds=1), "24 hours"),
    ],
)
def test_check_window_rejects(start: datetime, end: datetime, message: str) -> None:
    with pytest.raises(HTTPException) as e:
        check_window(start, end, timedelta(hours=24))
    assert e.value.status_code == 400
    assert message in str(e.value.detail)


def test_parse_bbox() -> None:
    assert parse_bbox("7.5,54.5,15.5,58").max_lat == 58.0
    for bad in ("1,2,3", "15,54,7,58", "x,1,2,3"):
        with pytest.raises(HTTPException) as e:
            parse_bbox(bad)
        assert e.value.status_code == 422


def test_selected_area() -> None:
    area = SelectedArea(west=10, south=55, east=11, north=56)
    assert area.model_dump() == {"west": 10, "south": 55, "east": 11, "north": 56}
    with pytest.raises(ValidationError):
        SelectedArea(west=11, south=55, east=10, north=56)
    with pytest.raises(ValidationError):
        SelectedArea(west=10, south=55, east=10, north=56)


def test_agent_question_length() -> None:
    assert AgentQuestion(question="x").selected_area is None
    with pytest.raises(ValidationError):
        AgentQuestion(question="")
    with pytest.raises(ValidationError):
        AgentQuestion(question="x" * 2001)
