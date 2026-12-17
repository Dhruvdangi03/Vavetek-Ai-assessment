import json

import pytest

from nav_agent.scene import MalformedInput, load_scene, parse_scene
from tests.conftest import DATASETS


def raw_case_a() -> dict:
    return json.loads((DATASETS / "case_a.json").read_text())


def test_loads_case_a(scene_a):
    assert scene_a.id == "A"
    assert scene_a.start == (1.0, 5.0, 2.0)
    assert [o.id for o in scene_a.obstacles] == ["O1"]
    assert scene_a.preference == "shortest"


def test_round_trip_through_dict(scene_b):
    assert parse_scene(scene_b.to_dict()) == scene_b


def test_missing_field_is_rejected():
    data = raw_case_a()
    del data["goal"]
    with pytest.raises(MalformedInput, match="goal"):
        parse_scene(data)


@pytest.mark.parametrize("field, bad_value", [
    ("start", [1, 2]),
    ("start", [1, "x", 2]),
    ("max_altitude", "high"),
    ("max_distance", 0),
    ("clearance", -1),
    ("preference", "fastest"),
    ("obstacles", {"id": "O1"}),
])
def test_bad_values_are_rejected(field, bad_value):
    data = raw_case_a()
    data[field] = bad_value
    with pytest.raises(MalformedInput):
        parse_scene(data)


def test_obstacle_with_min_above_max_is_rejected():
    data = raw_case_a()
    data["obstacles"][0]["min"] = [7, 3, 0]
    with pytest.raises(MalformedInput, match="min"):
        parse_scene(data)


def test_invalid_json_file(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text("{ not json")
    with pytest.raises(MalformedInput, match="not valid JSON"):
        load_scene(path)


def test_missing_file(tmp_path):
    with pytest.raises(MalformedInput, match="not found"):
        load_scene(tmp_path / "nope.json")
