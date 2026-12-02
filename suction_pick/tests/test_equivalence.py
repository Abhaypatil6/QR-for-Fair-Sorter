"""Regression guard for the planner speed-ups: the grasps must stay what the original code produced.

tests/golden_grasps.json was made by the pre-optimisation planner/affordance code (rounded to 1e-6).
The saved real captures live in output/ (git-ignored): a case whose folder is missing is skipped.
"""
import copy
import json
import unittest
from pathlib import Path

import numpy as np

from suction_pick.settings.config import AffordanceParams, Gripper, PlannerParams, robot_ee_geometry
from suction_pick.sim import synthetic as S

HERE = Path(__file__).resolve().parent
GOLDEN = HERE / "golden_grasps.json"
OUTPUT = HERE.parent / "output"
CAPTURES = ["pick_20261126_151052", "pick_20261127_113116"]

# The bin the captures were planned with (fixed here: data/bin.json changes whenever the bin is re-measured).
BIN = {"corners_base": np.array([[272.86, -1164.49, 301.06], [750.3, -866.46, 303.97],
                                 [526.18, -507.24, 284.6], [48.74, -805.26, 281.69]]),
       "normal_base": np.array([-0.02857, 0.03604, 0.99894])}


def _walls(height=210.0, step=5.0):
    C, n = BIN["corners_base"], BIN["normal_base"]
    hs = np.arange(0.0, height + 1e-6, step)
    out = []
    for i in range(4):
        a, b = C[i], C[(i + 1) % 4]
        ts = np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / step) + 1))
        edge = a + ts[:, None] * (b - a)
        out.append((edge[:, None, :] + hs[None, :, None] * n).reshape(-1, 3))
    return np.vstack(out)


def _inside(points):
    C = BIN["corners_base"][:, :2]
    P = np.nan_to_num(points[..., :2], nan=1e9)
    inside = np.ones(P.shape[:2], bool)
    u, v = C[1] - C[0], C[2] - C[1]
    sign = np.sign(u[0] * v[1] - u[1] * v[0])
    for i in range(4):
        a, b = C[i], C[(i + 1) % 4]
        cross = (b[0] - a[0]) * (P[..., 1] - a[1]) - (b[1] - a[1]) * (P[..., 0] - a[0])
        inside &= np.sign(cross) * sign >= 0
    return inside & np.isfinite(points).all(axis=2)


def _round(o):
    if isinstance(o, dict):
        return {str(k): _round(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_round(v) for v in o]
    if isinstance(o, np.ndarray):
        return _round(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (float, np.floating)):
        return round(float(o), 6)
    if isinstance(o, (int, np.integer)):
        return int(o)
    return o


def _plan(mods, points, depth, fx, gripper, aff, pp, table=None, region=None, walls=None):
    geometry, affordance, planner = mods
    surface = affordance.compute_affordance(points, depth, fx, gripper.cup_radius, aff, table=table, region=region)
    grasps, info = planner.plan(surface, gripper, pp, obstacles=walls)
    return _round({
        "stats": surface.stats, "info": info,
        "grasps": [{"tcp": g.tcp, "R": g.R, "cups": g.cups, "active": g.active, "labels": g.cup_labels,
                    "n_objects": g.n_objects, "score": g.score, "terms": g.terms} for g in grasps]})


def run_case(name, mods):
    """Plan one case exactly as cli.run_pipeline / cmd_demo do; `mods` = (geometry, affordance, planner)."""
    geometry = mods[0]
    if name.startswith("demo"):
        multi = name == "demo_multi"
        depth, _ = S.render()
        gripper = Gripper(cup_xy=[[-35.0, 0.0], [35.0, 0.0]], cup_diameter=30.0, body_radius=45.0,
                          camera_radius=50.0, **robot_ee_geometry())
        pp = PlannerParams(voxel=5.0, min_points_per_voxel=3, max_tilt=45.0, max_objects=99 if multi else 1)
        points = geometry.transform(geometry.T_UP_FROM_CAMERA, geometry.depth_to_points(depth, S.K))
        return _plan(mods, points, depth, float(S.K[0, 0]), gripper,
                     AffordanceParams(flatness=2.0, min_height=8.0, max_tilt=45.0, max_range=1200.0), pp)
    d = OUTPUT / name
    depth, K, T = np.load(d / "depth_mm.npy"), np.load(d / "K.npy"), np.load(d / "T_plan_cam.npy")
    gripper = Gripper(cup_xy=[[-35.0, 0.0], [35.0, 0.0]], cup_diameter=30.0, body_radius=45.0,
                      camera_radius=50.0, **robot_ee_geometry())
    aff = AffordanceParams(flatness=2.0, min_height=8.0, max_tilt=45.0, max_range=1200.0)
    pp = PlannerParams(voxel=5.0, min_points_per_voxel=3, max_tilt=45.0, max_objects=1)
    C, nb = BIN["corners_base"], BIN["normal_base"]
    table = (nb, -float(nb @ C.mean(axis=0)))
    points = geometry.transform(T, geometry.depth_to_points(depth, K))
    T_cam_base = np.linalg.inv(T)
    far = float((C @ T_cam_base[:3, :3].T + T_cam_base[:3, 3])[:, 2].max())
    if aff.max_range > 0 and far + 50 > aff.max_range:
        aff.max_range = far + 50
    return _plan(mods, points, depth, float(K[0, 0]), gripper, aff, pp, table, _inside(points), _walls())


def current_modules():
    from suction_pick.planning import planner
    from suction_pick.vision import affordance, geometry
    return geometry, affordance, planner


class Equivalence(unittest.TestCase):
    golden = json.loads(GOLDEN.read_text()) if GOLDEN.exists() else {}

    def check(self, name):
        if name not in self.golden:
            self.skipTest(f"no golden data for {name}")
        if not name.startswith("demo") and not (OUTPUT / name / "depth_mm.npy").exists():
            self.skipTest(f"saved capture output/{name} is missing (output/ is git-ignored)")
        got = run_case(name, current_modules())
        want = self.golden[name]
        self.assertEqual(got["info"], want["info"])
        self.assertEqual(got["stats"], want["stats"])
        self.assertEqual(len(got["grasps"]), len(want["grasps"]))
        for i, (a, b) in enumerate(zip(got["grasps"], want["grasps"])):
            self.assertEqual(a, b, f"{name}: grasp {i} differs from the original planner")

    def test_demo_scene(self):
        self.check("demo")

    def test_demo_scene_multi_object(self):
        self.check("demo_multi")

    def test_capture_1(self):
        self.check(CAPTURES[0])

    def test_capture_2(self):
        self.check(CAPTURES[1])


if __name__ == "__main__":
    unittest.main()
