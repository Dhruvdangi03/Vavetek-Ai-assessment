"""Independent check of result files, written the way a grader would check them.

It does NOT reuse the agent's geometry: it samples every route every 0.02 m and
measures distances by brute force, then checks the schema, validity, the metrics
(±0.01 m) and the 1.5 m distinctness rule. It is meant for the public cases:
bounds are taken as 0..10 m and obstacles are looked up by id in datasets/.

    python scripts/check_results.py results/*.json
"""

import json
import math
import sys
from pathlib import Path

import jsonschema

ROOT = Path(__file__).resolve().parent.parent
STEP = 0.02


def samples(waypoints):
    points = [waypoints[0]]
    for a, b in zip(waypoints, waypoints[1:]):
        n = max(1, math.ceil(math.dist(a, b) / STEP))
        points += [[a[i] + (b[i] - a[i]) * k / n for i in range(3)] for k in range(1, n + 1)]
    return points


def box_distance(p, low, high):
    return math.sqrt(sum(max(lo - v, 0, v - hi) ** 2 for v, lo, hi in zip(p, low, high)))


def far_point_exists(route_a, route_b):
    pts_b = samples(route_b)
    return any(min(math.dist(p, q) for q in pts_b) >= 1.5 for p in samples(route_a)[::5])


def check(path, obstacles_by_id, schema):
    result = json.loads(Path(path).read_text())
    jsonschema.validate(result, schema)
    c = result["constraints_applied"]
    problems = []
    for route in result["routes"]:
        wps = route["waypoints"]
        pts = samples(wps)
        length = sum(math.dist(a, b) for a, b in zip(wps, wps[1:]))
        clearance = min((box_distance(p, *obstacles_by_id[o]) for p in pts for o in c["obstacle_ids"]),
                        default=math.inf)
        if wps[0] != c["start"] or wps[-1] != c["goal"]:
            problems.append(f"{route['id']}: wrong start/goal")
        if any(not 0 - 1e-6 <= v <= 10 + 1e-6 for p in wps for v in p):
            problems.append(f"{route['id']}: out of bounds")
        if any(p[2] > c["max_altitude"] + 1e-6 for p in wps):
            problems.append(f"{route['id']}: above altitude cap")
        if clearance < c["clearance"] - 1e-6:
            problems.append(f"{route['id']}: clearance {clearance:.4f} < {c['clearance']}")
        if length > c["max_distance"] + 1e-6:
            problems.append(f"{route['id']}: too long")
        if abs(length - route["length_m"]) > 0.01 or abs(clearance - route["min_clearance_m"]) > 0.01:
            problems.append(f"{route['id']}: metrics differ ({length:.3f}, {clearance:.3f})")
    routes = result["routes"]
    for i in range(len(routes)):
        for j in range(i + 1, len(routes)):
            a, b = routes[i]["waypoints"], routes[j]["waypoints"]
            if not (far_point_exists(a, b) and far_point_exists(b, a)):
                problems.append(f"{routes[i]['id']} and {routes[j]['id']} are not distinct")
    print(f"{path}: status={result['status']} routes={len(routes)} "
          f"{'OK' if not problems else 'PROBLEMS: ' + '; '.join(problems)}")
    return not problems


if __name__ == "__main__":
    schema = json.loads((ROOT / "schema" / "result.schema.json").read_text())
    obstacles = {}
    for scene in (ROOT / "datasets").glob("*.json"):
        for o in json.loads(scene.read_text())["obstacles"]:
            obstacles[o["id"]] = (o["min"], o["max"])
    ok = all([check(p, obstacles, schema) for p in sys.argv[1:]])
    sys.exit(0 if ok else 1)
