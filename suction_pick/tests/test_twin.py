"""Digital twin: fidelity to the repo's own robot / camera code. No hardware, no display."""

from __future__ import annotations

import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

from cube_pick.config import CAM_TOOL, SUCTION_TOOL, TOOL_COORDS
from cube_pick.robot.home_pos import HOME_POSE, home_joints, home_pos
from cube_pick.robot.pick_cube import CAM_RPY_DEFAULT, Cell, T_to_pose
from suction_pick.robot.calibrate import load_cam_calib
from suction_pick.sim import twin as W
from suction_pick.vision.camera import median_capture
from suction_pick.vision.geometry import depth_to_points, transform

HOVER = [60.0, -100.0, -60.0, -130.0, 80.0, 40.0]


def _cell(robot):
    rpy, xyz, _ = load_cam_calib(CAM_RPY_DEFAULT, TOOL_COORDS[CAM_TOOL][:3])
    return Cell(robot, CAM_TOOL, SUCTION_TOOL, 0.0, rpy, cam_xyz=xyz)


def _grasp_pose(parcel, lift):
    centre, n = W.top_of(parcel)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([parcel.T[:3, 0], -parcel.T[:3, 1], -n])
    T[:3, 3] = centre + n * lift
    return T_to_pose(T)


class TwinTest(unittest.TestCase):
    def setUp(self):
        self.robot, self.camera, self.scene = W.make_twin(seed=0, n_parcels=5, time_scale=40.0)

    def test_cell_convention_and_home(self):
        _cell(self.robot)                                    # raises if the Euler / tool convention is off
        flange = self.robot.GetActualToolFlangePose()[1]
        self.assertLess(np.linalg.norm(np.subtract(flange[:3], HOME_POSE[:3])), 0.5)
        self.robot.teleport(W.HOME_SEED)
        home_pos(self.robot, vel=100)
        self.assertEqual(len(home_joints(self.robot)), 6)
        self.assertLess(np.linalg.norm(np.subtract(self.robot.GetActualToolFlangePose()[1][:3], HOME_POSE[:3])), 0.5)

    def test_scene(self):
        s = W.TwinScene(n_parcels=5, seed=3)
        self.assertEqual(s.parcels_in_bin(), 5)
        for p in s.parcels():
            self.assertTrue(s.inside_bin(s.to_plane(p.T[:3, 3])[:, :2]).all())
            self.assertTrue(80 <= p.size[0] <= 160 and 60 <= p.size[1] <= 120 and 40 <= p.size[2] <= 100)
        self.assertEqual(W.TwinScene(n_parcels=5, seed=3).parcels()[0].size.tolist(), s.parcels()[0].size.tolist())
        added = s.refill(7)                                  # the bin may be too full for all of them
        self.assertEqual(s.parcels_in_bin(), 5 + added)
        self.assertGreaterEqual(added, 1)

    def test_camera_depth_and_planner(self):
        bgr, depth, K = median_capture(self.camera, 3, 1)
        self.assertEqual(depth.shape, (480, 640))
        T = self.camera.T_base_cam()
        pts = transform(T, depth_to_points(depth, K))
        flat = pts.reshape(-1, 3)
        uvh = self.scene.to_plane(flat[np.isfinite(flat).all(axis=1) & (depth.reshape(-1) > 0)])
        inside = uvh[self.scene.inside_bin(uvh[:, :2])]
        self.assertLess(abs(np.median(inside[np.abs(inside[:, 2]) < 8, 2])), 5.0)
        self.assertLess(abs(inside[:, 2].max() - max(p.size[2] for p in self.scene.parcels())), 10.0)
        # the REAL planner on the capture finds a grasp
        from suction_pick.app import cli
        args = cli.build_parser().parse_args(["pick"])
        args.frame_name = "robot base frame"
        with tempfile.TemporaryDirectory() as d:
            _, grasps, _ = cli.run_pipeline(bgr, depth, K, pts, T, args, Path(d))
        self.assertGreaterEqual(len(grasps), 1)

    def test_camera_speed(self):
        self.camera.realtime = False
        self.camera.read()
        self.scene.version += 1
        t0 = time.monotonic()
        self.camera.read()
        self.assertLess(time.monotonic() - t0, 0.5)

    def test_pick_carry_deliver(self):
        cell = _cell(self.robot)
        parcel = self.scene.parcels()[0]
        cell.move_ptp(_grasp_pose(parcel, 120), 70, "hover")
        self.robot.SetDO(0, 1)
        cell.move(_grasp_pose(parcel, -3), 10, "grasp")
        self.assertTrue(self.scene.is_held())
        self.assertEqual(self.scene.parcels_in_bin(), 4)
        z = self.robot.tcp_T()[2, 3]
        cell.move(_grasp_pose(parcel, 150), 20, "lift")
        held_T = self.scene.render_objects(self.robot.tcp_T())[-1][1]
        self.assertGreater(held_T[2, 3], z + 100)           # the parcel travelled with the TCP
        home_pos(self.robot, vel=70)
        self.robot.SetDO(0, 0)
        self.assertEqual(self.scene.delivered(), 1)
        self.assertFalse(self.scene.is_held())

    def test_qr_stage_lift(self):
        cell = _cell(self.robot)
        parcel = self.scene.parcels()[0]
        cell.move_ptp(_grasp_pose(parcel, 120), 70, "hover")
        self.robot.SetDO(0, 1)
        cell.move(_grasp_pose(parcel, -3), 10, "grasp")
        self.assertIsNone(self.scene.qr_text(self.robot._q, self.robot.tcp_T()[2, 3]))
        cell.move(_grasp_pose(parcel, 150), 20, "lift")
        self.assertEqual(self.scene.qr_text(self.robot._q, self.robot.tcp_T()[2, 3]), parcel.qr)

    def test_stop_from_other_thread(self):
        self.robot.time_scale = 1.0
        seen = []
        t = threading.Timer(0.3, lambda: (self.robot.StopMotion(), seen.append(time.monotonic())))
        t.start()
        t0 = time.monotonic()
        self.assertEqual(self.robot.MoveJ(HOVER, 0, 0, vel=10), 0)
        self.assertLess(time.monotonic() - seen[0], 0.05)
        self.assertEqual(self.robot.robot_state_pkg.motion_done, 1)
        self.assertFalse(np.allclose(self.robot._q, HOVER, atol=1))
        self.robot.time_scale = 100.0
        self.assertEqual(self.robot.MoveJ(HOVER, 0, 0, vel=100), 0)      # works again
        self.assertTrue(np.allclose(self.robot._q, HOVER, atol=1e-6))

    def test_live_state_during_motion(self):
        self.robot.time_scale = 2.0
        samples = []
        th = threading.Thread(target=lambda: self.robot.MoveJ(HOVER, 0, 0, vel=50))
        th.start()
        while th.is_alive():
            samples.append(tuple(self.robot.robot_state_pkg.flange_cur_pos[:3]))
            time.sleep(0.01)
        self.assertGreater(len(set(samples)), 10)

    def test_fault_and_limits(self):
        self.robot.inject_fault(1, 33)
        self.assertEqual(self.robot.GetRobotErrorCode()[1], [1, 33])
        self.assertNotEqual(self.robot.MoveJ(HOVER, 0, 0), 0)
        self.robot.ResetAllError()
        self.assertEqual(self.robot.robot_state_pkg.main_code, 0)
        self.assertEqual(self.robot.MoveJ(HOVER, 0, 0, vel=100), 0)
        self.assertEqual(self.robot.MoveJ([0, 0, 0, 0, 0, 200], 0, 0), W.ERR_LIMIT)
        err, _ = self.robot.GetInverseKin(0, [5000, 0, 0, 0, 0, 0], -1)      # out of reach
        self.assertNotEqual(err, 0)

    def test_suction_io(self):
        self.assertEqual(self.robot.SetDO(0, 1), 0)
        self.assertEqual(self.robot.robot_state_pkg.cl_dgt_output_l & 1, 1)
        self.assertEqual(self.robot.SetDO(0, 0), 0)
        self.assertEqual(self.robot.GetDI(0), (0, 0))
        self.assertNotEqual(self.robot.SetDO(99, 1), 0)


if __name__ == "__main__":
    unittest.main()
