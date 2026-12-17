import pytest

from nav_agent.validation import BadRouteShape, validate_route

START, GOAL = (1, 5, 2), (9, 5, 2)


def test_sample_routes_from_the_brief_are_valid(scene_a):
    # Route R1 from examples/sample_result_case_a.json
    report = validate_route([START, (3.4, 7.6, 2), (6.6, 7.6, 2), GOAL], scene_a)
    assert report.is_valid
    assert report.length_m == pytest.approx(10.277, abs=0.001)
    assert report.min_clearance_m == pytest.approx(0.6, abs=0.001)


def test_straight_line_through_obstacle_is_invalid(scene_a):
    report = validate_route([START, GOAL], scene_a)
    assert not report.is_valid
    assert report.failed_checks == ["obstacle_clearance"]
    assert report.min_clearance_m == 0


def test_segment_between_valid_waypoints_is_still_checked(scene_a):
    # Both middle waypoints are clear of O1, but the segment between them cuts its corner.
    report = validate_route([START, (3.0, 2.0, 2), (7.0, 4.5, 2), GOAL], scene_a)
    assert "obstacle_clearance" in report.failed_checks


def test_touching_the_clearance_exactly_is_valid(scene_a):
    # y = 7.5 is exactly 0.5 m from O1 (y max = 7).
    report = validate_route([START, (3.5, 7.5, 2), (6.5, 7.5, 2), GOAL], scene_a)
    assert report.checks["obstacle_clearance"]
    assert report.min_clearance_m == pytest.approx(0.5)


def test_out_of_bounds(scene_a):
    report = validate_route([START, (5, 11, 2), GOAL], scene_a)
    assert report.failed_checks == ["bounds"]


def test_above_altitude_cap(scene_b):
    # Over the top of O1 needs z = 5.5, but case B caps altitude at 4 m.
    report = validate_route([START, (3.5, 5, 5.5), (6.5, 5, 5.5), GOAL], scene_b)
    assert "altitude" in report.failed_checks


def test_too_long(scene_a):
    long_route = [START, (1, 9.9, 9), (9, 9.9, 9), (9, 0.1, 9), GOAL]
    report = validate_route(long_route, scene_a.with_changes(max_distance=20))
    assert "distance" in report.failed_checks


def test_route_must_start_and_end_correctly(scene_a):
    with pytest.raises(BadRouteShape):
        validate_route([(0, 0, 0), GOAL], scene_a)
    with pytest.raises(BadRouteShape):
        validate_route([START], scene_a)
