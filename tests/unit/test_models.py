import pytest
from pydantic import ValidationError

from ais.models import BBox, LineString


def test_bbox_parse() -> None:
    b = BBox.parse("7.5,54.5,15.5,58")
    assert (b.min_lon, b.min_lat, b.max_lon, b.max_lat) == (7.5, 54.5, 15.5, 58.0)
    assert b.area_deg2 == pytest.approx(8.0 * 3.5)


def test_bbox_parse_tolerates_spaces() -> None:
    assert BBox.parse(" 1, 2 ,3 ,4") == BBox(min_lon=1, min_lat=2, max_lon=3, max_lat=4)


@pytest.mark.parametrize("text", ["1,2,3", "1,2,3,4,5", "", "a,b,c,d"])
def test_bbox_parse_rejects_malformed(text: str) -> None:
    with pytest.raises(ValueError):
        BBox.parse(text)


@pytest.mark.parametrize(
    "text",
    [
        "3,2,1,4",
        "1,4,3,2",
        "1,2,1,4",
        "1,2,3,2",
        "-181,0,1,1",
        "0,-91,1,1",
        "0,0,181,1",
        "0,0,1,91",
    ],
)
def test_bbox_rejects_unordered_or_out_of_range(text: str) -> None:
    with pytest.raises(ValidationError):
        BBox.parse(text)


def test_linestring_is_geojson() -> None:
    line = LineString(coordinates=[(8.0, 55.0), (8.1, 55.1)])
    assert line.model_dump() == {"type": "LineString", "coordinates": [(8.0, 55.0), (8.1, 55.1)]}
