from nav_agent.feasibility import prove_infeasible
from nav_agent.scene import Box


def test_case_c_wall_is_proven_infeasible(scene_c):
    proof = prove_infeasible(scene_c)
    assert proof is not None
    assert proof.code == "WALL_SEPARATES_START_GOAL"
    assert "wall" in proof.reason


def test_open_scenes_have_no_proof(scene_a, scene_b):
    assert prove_infeasible(scene_a) is None
    assert prove_infeasible(scene_b) is None


def test_wall_with_a_wide_enough_gap_is_not_infeasible(scene_c):
    # Lower the wall to z <= 8: a 1 m gap below the 9 m cap is left open.
    lower_wall = Box("wall", (4, 0, 0), (6, 10, 8))
    assert prove_infeasible(scene_c.with_changes(obstacles=(lower_wall,))) is None


def test_wall_with_a_gap_smaller_than_clearance_is_infeasible(scene_c):
    # Gap of 0.3 m below the cap, less than the 0.5 m clearance.
    wall = Box("wall", (4, 0, 0), (6, 10, 8.7))
    assert prove_infeasible(scene_c.with_changes(obstacles=(wall,))).code == "WALL_SEPARATES_START_GOAL"


def test_start_inside_obstacle_clearance(scene_a):
    proof = prove_infeasible(scene_a.with_changes(start=(3.8, 5, 2)))
    assert proof.code == "START_OR_GOAL_INVALID"


def test_goal_above_altitude_cap(scene_a):
    proof = prove_infeasible(scene_a.with_changes(max_altitude=1.5))
    assert proof.code == "START_OR_GOAL_INVALID"


def test_distance_limit(scene_a):
    proof = prove_infeasible(scene_a.with_changes(max_distance=7.5))
    assert proof.code == "DISTANCE_LIMIT"
