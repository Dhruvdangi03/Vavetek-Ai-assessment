import math

import pytest

from nav_agent.geometry import (path_length, point_box_distance, point_segment_distance,
                                sample_path, segment_box_distance)
from nav_agent.scene import Box

UNIT_BOX = Box("b", (0, 0, 0), (1, 1, 1))


def test_point_box_distance():
    assert point_box_distance((0.5, 0.5, 0.5), UNIT_BOX) == 0          # inside
    assert point_box_distance((2, 0.5, 0.5), UNIT_BOX) == pytest.approx(1)  # face
    assert point_box_distance((2, 2, 2), UNIT_BOX) == pytest.approx(math.sqrt(3))  # corner


def test_segment_passing_through_box_has_zero_distance():
    assert segment_box_distance((-1, 0.5, 0.5), (2, 0.5, 0.5), UNIT_BOX) == pytest.approx(0)


def test_segment_closest_point_is_in_the_middle():
    # Both ends are far away, but the middle passes 0.25 m above the box.
    d = segment_box_distance((-5, 0.5, 1.25), (5, 0.5, 1.25), UNIT_BOX)
    assert d == pytest.approx(0.25, abs=1e-9)


def test_segment_passing_a_corner_diagonally():
    # Passes the edge x=1,y=1 at a diagonal distance of sqrt(0.5^2 + 0.5^2).
    d = segment_box_distance((3, 0, 0.5), (0, 3, 0.5), UNIT_BOX)
    assert d == pytest.approx(math.sqrt(0.5), abs=1e-9)


def test_path_length_and_sampling():
    path = [(0, 0, 0), (3, 0, 0), (3, 4, 0)]
    assert path_length(path) == pytest.approx(7)
    samples = sample_path(path, 0.5)
    assert samples[0] == path[0] and samples[-1] == path[-1]
    assert len(samples) == 1 + 6 + 8


def test_point_segment_distance():
    assert point_segment_distance((1, 1, 0), (0, 0, 0), (2, 0, 0)) == pytest.approx(1)
    assert point_segment_distance((5, 0, 0), (0, 0, 0), (2, 0, 0)) == pytest.approx(3)


def test_exact_segment_distance_matches_dense_sampling():
    # Compare the closed form against brute force on a few awkward segments.
    from nav_agent.geometry import lerp
    box = Box("b", (4, 3, 0), (6, 7, 5))
    segments = [((1, 5, 2), (3.4, 7.6, 2)), ((3.0, 2.0, 2), (7.0, 4.5, 2)),
                ((0, 0, 9), (10, 10, 0)), ((6.5, 7.5, 5.5), (3.5, 7.5, 5.5))]
    for a, b in segments:
        brute = min(point_box_distance(lerp(a, b, i / 20000), box) for i in range(20001))
        assert segment_box_distance(a, b, box) == pytest.approx(brute, abs=1e-4)
