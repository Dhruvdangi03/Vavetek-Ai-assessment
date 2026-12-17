import pytest

from nav_agent.distinctness import are_distinct
from nav_agent.planners import generate_routes
from nav_agent.validation import validate_route


def check(candidate, scene):
    return validate_route(list(candidate.waypoints), scene)


def test_direct_is_the_straight_line(scene_a):
    [candidate] = generate_routes("direct", scene_a)
    assert candidate.waypoints == (scene_a.start, scene_a.goal)


def test_detour_goes_around_o1_on_each_side(scene_a):
    candidates = generate_routes("detour", scene_a)
    results = {c.label.split()[1]: check(c, scene_a) for c in candidates}
    assert results["+y"].is_valid and results["-y"].is_valid and results["+z"].is_valid
    assert results["-z"].failed_checks == ["bounds"]   # under the box is below the floor


def test_detour_in_case_b_respects_the_new_limits(scene_b):
    results = {c.label.split()[1]: check(c, scene_b) for c in generate_routes("detour", scene_b)}
    assert results["+y"].is_valid
    assert "altitude" in results["+z"].failed_checks     # cap is 4 m now
    assert "obstacle_clearance" in results["-y"].failed_checks  # too close to O2


def test_grid_astar_finds_a_short_valid_route(scene_a):
    [candidate] = generate_routes("grid_astar", scene_a, {"avoid_existing": False})
    report = check(candidate, scene_a)
    assert report.is_valid
    assert report.length_m < 10.5


def test_grid_astar_avoids_existing_routes(scene_b):
    first = generate_routes("grid_astar", scene_b)[0].waypoints
    second = generate_routes("grid_astar", scene_b, {}, [list(first)])[0].waypoints
    assert check_valid_all(scene_b, first, second)
    assert are_distinct(list(first), list(second))


def check_valid_all(scene, *routes):
    return all(validate_route(list(r), scene).is_valid for r in routes)


def test_clearance_weight_gives_more_clearance(scene_b):
    plain = check(generate_routes("grid_astar", scene_b)[0], scene_b)
    safe = check(generate_routes("grid_astar", scene_b, {"clearance_weight": 2})[0], scene_b)
    assert safe.is_valid and safe.min_clearance_m > plain.min_clearance_m + 0.5


def test_grid_astar_returns_nothing_when_walled_off(scene_c):
    assert generate_routes("grid_astar", scene_c, {"resolution": 1.0}) == []


def test_bad_strategy_and_parameters(scene_a):
    with pytest.raises(ValueError, match="unknown strategy"):
        generate_routes("teleport", scene_a)
    with pytest.raises(ValueError, match="resolution"):
        generate_routes("grid_astar", scene_a, {"resolution": 0.001})
    with pytest.raises(ValueError, match="margin"):
        generate_routes("detour", scene_a, {"margin": "big"})
