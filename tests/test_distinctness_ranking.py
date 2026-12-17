from nav_agent.distinctness import are_distinct
from nav_agent.ranking import ValidRoute, rank_routes, select_distinct

START, GOAL = (1, 5, 2), (9, 5, 2)
PLUS_Y = [START, (3.4, 7.6, 2), (6.6, 7.6, 2), GOAL]
MINUS_Y = [START, (3.4, 2.2, 2), (6.6, 2.2, 2), GOAL]
WIGGLE = [START, (3.4, 7.9, 2), (6.6, 7.9, 2), GOAL]  # 0.3 m away from PLUS_Y


def route(rid, waypoints, length, clearance):
    return ValidRoute(rid, tuple(waypoints), length, clearance)


def test_opposite_sides_are_distinct():
    assert are_distinct(PLUS_Y, MINUS_Y)


def test_a_wiggle_is_not_distinct():
    assert not are_distinct(PLUS_Y, WIGGLE)


def test_shortest_ranks_by_length():
    a, b = route("a", PLUS_Y, 10.5, 0.6), route("b", MINUS_Y, 10.2, 0.6)
    assert [r.id for r in rank_routes([a, b], "shortest")] == ["b", "a"]


def test_clearance_ranks_by_clearance():
    a, b = route("a", PLUS_Y, 10.5, 0.9), route("b", MINUS_Y, 10.2, 0.6)
    assert [r.id for r in rank_routes([a, b], "clearance")] == ["a", "b"]


def test_length_tie_is_broken_by_clearance():
    # 0.0005 m apart is a tie on length, so the larger clearance wins.
    a, b = route("a", PLUS_Y, 10.0005, 0.9), route("b", MINUS_Y, 10.0, 0.6)
    assert [r.id for r in rank_routes([a, b], "shortest")] == ["a", "b"]


def test_full_tie_is_broken_by_waypoint_count_then_order():
    short = route("s", [START, (5, 9, 2), GOAL], 10, 1)
    low = route("lo", [START, (3, 2, 2), (7, 2, 2), GOAL], 10, 1)
    high = route("hi", [START, (3, 8, 2), (7, 8, 2), GOAL], 10, 1)
    assert [r.id for r in rank_routes([high, low, short], "shortest")] == ["s", "lo", "hi"]


def test_select_distinct_skips_near_duplicates():
    best = route("best", PLUS_Y, 10.2, 0.6)
    dup = route("dup", WIGGLE, 10.3, 0.9)
    other = route("other", MINUS_Y, 10.5, 0.8)
    chosen = select_distinct([dup, other, best], "shortest")
    assert [r.id for r in chosen] == ["best", "other"]
