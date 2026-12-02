"""Shared pick helpers, the QR-scan raise, the camera session, CLI/outputs plumbing. No hardware:
a fake Fairino RPC (just enough for the real `Cell`), fake cameras, temporary folders."""
import io
import re
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
import warnings
import xmlrpc.server
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import cv2
import numpy as np

import cube_pick.robot.pick_cube as pick_cube
from cube_pick.config import tool_coord
from cube_pick.robot.pick_cube import VEL_LIFT, Cell, T_to_pose, pose_to_T
from suction_pick.app import cli
from suction_pick.planning.planner import Grasp
from suction_pick.robot import fence as fence_mod
from suction_pick.robot import pick as pick_mod
from suction_pick.robot import pick_qr, workcell
from suction_pick.robot.fence import Fence, FenceStop, stop_motion
from suction_pick.vision import camera as camera_mod
from suction_pick.vision.camera import CameraSession, capture, median_capture
from suction_pick.vision.qr import QRScanner

REPO = Path(__file__).resolve().parents[2]


class Quiet(unittest.TestCase):
    """The helpers print a lot ([MOVE], [IK], ...): keep the test output readable."""

    def setUp(self):
        p = mock.patch("sys.stdout", new_callable=io.StringIO)
        self.out = p.start()
        self.addCleanup(p.stop)


# ── fakes ────────────────────────────────────────────────────────────────────────────────
class FakeRobot:
    """The part of the Fairino RPC that Cell / home_joints / the pick helpers call. Tool 0 is active, so
    the controller's IK target is the flange pose. `ik(pose, ref)` -> (err, joints) is replaceable."""

    def __init__(self, flange=(400.0, -700.0, 600.0, 170.0, 15.0, 30.0), joints=(10.0, -80.0, 90.0, -100.0, -90.0, 0.0)):
        self.flange, self.joints = list(flange), list(joints)
        self.state = NS(robot_mode=0, robot_state=1, main_code=0, sub_code=0, flange_cur_pos=list(flange),
                        jt_cur_pos=list(joints))
        self.robot_state_pkg = self.state
        self.refs, self.moves, self.motion_done = [], [], 1
        self.max_flange_z = 1e9
        self.ik = self._ik

    def _ik(self, pose, ref=None):
        if pose[2] > self.max_flange_z:
            return -1, None
        return 0, [q + 0.05 * (pose[2] - self.flange[2]) for q in self.joints]   # a smooth little step

    def GetActualTCPNum(self):
        return 0, 0

    def GetTCPOffset(self):
        return 0, [0.0] * 6

    def GetActualToolFlangePose(self):
        return 0, list(self.flange)

    def GetActualTCPPose(self):
        return 0, list(self.flange)

    def GetActualJointPosDegree(self):
        return 0, list(self.joints)

    def GetRobotMotionDone(self):
        return 0, self.motion_done

    def GetInverseKin(self, kind, pose, config):
        return self.ik(list(pose), None)

    def GetInverseKinRef(self, kind, pose, ref):
        self.refs.append(list(ref))
        return self.ik(list(pose), list(ref))

    def _arrive(self, tcp_pose, tool, joints):
        """The flange follows the TCP pose of a move (so later 'current pose' reads are right)."""
        self.flange = T_to_pose(pose_to_T(tcp_pose) @ np.linalg.inv(pose_to_T(tool_coord(tool))))
        self.joints = list(joints)
        self.state.flange_cur_pos, self.state.jt_cur_pos = list(self.flange), list(self.joints)

    def MoveL(self, pose, tool=0, user=0, joint_pos=None, vel=0, **kw):
        self.moves.append(("MoveL", list(pose), list(joint_pos)))
        self._arrive(pose, tool, joint_pos)
        return 0

    def MoveJ(self, joints, tool, user, desc_pos=None, vel=0, **kw):
        self.moves.append(("MoveJ", list(joints), list(desc_pos) if desc_pos else None))
        if desc_pos:
            self._arrive(desc_pos, tool, joints)
        else:
            self.joints = list(joints)
        return 0

    def SetDO(self, port, on, *a):
        self.moves.append(("DO", port, on))
        return 0

    SetToolDO = SetDO

    def GetDI(self, port, *a):
        return 0, 1

    def StopMotion(self):
        return 0


def new_cell(robot=None):
    robot = robot or FakeRobot()
    return robot, Cell(robot, 5, 1, 0.0, cam_rpy=None, cam_xyz=None)


def make_qr(text, size=300):
    img = cv2.QRCodeEncoder.create().encode(text)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_NEAREST)
    canvas = np.full((480, 640, 3), 200, np.uint8)
    canvas[90:90 + size, 170:170 + size] = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return canvas


class FakeCam:
    """Raw camera: read() -> (bgr, depth_m, ns) | None, .K, .stop(). `frames` is cycled."""

    def __init__(self, frames=None, none_first=0):
        self.K = np.array([[500.0, 0, 32], [0, 500.0, 24], [0, 0, 1]])
        self.frames, self.k, self.reads, self.stopped, self.none_first = frames, 0, 0, 0, none_first

    def read(self):
        self.reads += 1
        if self.reads <= self.none_first:
            return None
        if self.frames is not None:
            f = self.frames[self.k % len(self.frames)]
            self.k += 1
            return f
        self.k += 1
        depth = np.full((48, 64), 0.5 + 0.1 * (self.k - 1), np.float32)
        return np.full((48, 64, 3), self.k, np.uint8), depth, self.k

    def stop(self):
        self.stopped += 1


# ── Contract 1: camera ──────────────────────────────────────────────────────────────────
class CameraSessionTests(Quiet):
    def test_opens_lazily_once_and_is_reused(self):
        opened = []
        sess = CameraSession(factory=lambda: opened.append(FakeCam()) or opened[-1])
        self.assertEqual(opened, [])                       # nothing opened yet
        self.assertFalse(sess.is_open)
        sess.capture(n_frames=3, warmup=2)
        sess.capture(n_frames=3, warmup=2)
        self.assertEqual(len(opened), 1)                   # ONE camera for both captures
        self.assertEqual(opened[0].reads, 2 * (2 + 3))
        self.assertIs(sess.camera, opened[0])

    def test_median_depth_in_mm_and_outputs(self):
        cam = FakeCam()
        # frames 3, 4, 5 are the last n_frames=3 after warmup=2: depth 0.7 / 0.8 / 0.9 m -> median 800 mm
        bgr, depth, K = CameraSession(camera=cam).capture(n_frames=3, warmup=2)
        self.assertEqual(depth.shape, (48, 64))
        self.assertEqual(depth.dtype, np.float32)
        np.testing.assert_allclose(depth, 800.0, atol=1e-3)
        self.assertEqual(int(bgr[0, 0, 0]), 5)             # the LAST frame's colour image
        np.testing.assert_array_equal(K, cam.K)
        K[0, 0] = -1                                       # a copy: the camera's own K is untouched
        self.assertEqual(cam.K[0, 0], 500.0)

    def test_invalid_depth_is_ignored_or_zero(self):
        warnings.simplefilter("ignore", RuntimeWarning)    # numpy: "All-NaN slice" for the never-valid pixel

        def frame(v):
            d = np.full((4, 6), 1.0, np.float32)
            d[0, 0], d[0, 1] = v, 0.0                      # (0,0): bad in 2 of 3 frames; (0,1): bad in all
            return np.zeros((4, 6, 3), np.uint8), d, 0
        cam = FakeCam(frames=[frame(np.nan), frame(np.nan), frame(0.25)])
        _, depth, _ = median_capture(cam, n_frames=3, warmup=0)
        self.assertEqual(float(depth[0, 0]), 250.0)        # the one valid sample
        self.assertEqual(float(depth[0, 1]), 0.0)          # no valid sample -> 0
        self.assertEqual(float(depth[1, 1]), 1000.0)

    def test_none_frames_are_skipped_and_too_few_raises(self):
        _, depth, _ = median_capture(FakeCam(none_first=3), n_frames=2, warmup=1)
        self.assertEqual(depth.shape, (48, 64))
        with self.assertRaises(RuntimeError):
            median_capture(FakeCam(none_first=10 ** 6), n_frames=2, warmup=1)

    def test_close_stops_and_reopens_with_factory(self):
        made = []
        sess = CameraSession(factory=lambda: made.append(FakeCam()) or made[-1])
        sess.capture(n_frames=1, warmup=0)
        sess.close()
        sess.close()                                       # closing twice is harmless
        self.assertEqual(made[0].stopped, 1)
        self.assertFalse(sess.is_open)
        sess.capture(n_frames=1, warmup=0)
        self.assertEqual(len(made), 2)

    def test_injected_camera_is_never_replaced_by_the_real_one(self):
        cam = FakeCam()
        with mock.patch.object(camera_mod, "_open_orbbec", side_effect=AssertionError("real camera opened")):
            sess = CameraSession(camera=cam)
            sess.capture(n_frames=1, warmup=0)
            sess.close()
            self.assertEqual(cam.stopped, 1)
            with self.assertRaises(RuntimeError):
                sess.camera
            with self.assertRaises(RuntimeError):
                sess.capture()

    def test_read_delegates_so_a_session_can_stand_in_for_a_camera(self):
        cam = FakeCam()
        out = CameraSession(camera=cam).read()
        self.assertEqual(out[2], 1)

    def test_module_capture_without_camera_opens_and_closes(self):
        made = []
        with mock.patch.object(camera_mod, "_open_orbbec", lambda: made.append(FakeCam()) or made[-1]):
            capture(n_frames=2, warmup=1)
            self.assertEqual(made[0].stopped, 1)
            made.clear()
            with self.assertRaises(RuntimeError):          # still stopped when the capture fails
                with mock.patch.object(FakeCam, "read", lambda self: None):
                    capture(n_frames=2, warmup=1)
            self.assertEqual(made[0].stopped, 1)

    def test_module_capture_with_camera_leaves_it_open(self):
        cam = FakeCam()
        capture(n_frames=2, warmup=1, camera=cam)
        self.assertEqual(cam.stopped, 0)
        sess = CameraSession(camera=FakeCam())
        capture(n_frames=2, warmup=1, camera=sess)
        self.assertTrue(sess.is_open)

    def test_measure_and_plan_uses_the_given_session(self):
        cam = FakeCam()
        sess = CameraSession(camera=cam)
        cell = NS(wait_still=lambda: None, flange=lambda: np.eye(4), T_flange_optical=np.eye(4))
        seen = []
        out = pick_mod.measure_and_plan(cell, NS(frames=2), lambda *a: seen.append(a) or ["g"], camera=sess)
        self.assertEqual(out, ["g"])
        bgr, depth, K, points, T = seen[0]
        self.assertEqual(points.shape, depth.shape + (3,))
        self.assertTrue(sess.is_open)                      # not closed by measure_and_plan
        self.assertEqual(cam.stopped, 0)


class QRScannerSharedCamera(Quiet):
    def frames(self):
        return [(make_qr("BOX-1"), np.zeros((480, 640), np.float32), 0)]

    def test_shared_raw_camera_is_used_and_not_closed(self):
        cam = FakeCam(frames=self.frames())
        sc = QRScanner(camera=cam)
        self.assertEqual(sc.scan("after lift", timeout=5, warmup=0), ["BOX-1"])
        sc.close()
        self.assertEqual(cam.stopped, 0)
        self.assertGreaterEqual(cam.reads, 1)

    def test_shared_session_stays_open(self):
        cam = FakeCam(frames=self.frames())
        sess = CameraSession(camera=cam)
        sc = QRScanner(camera=sess)
        self.assertEqual(sc.scan("x", timeout=5, warmup=1), ["BOX-1"])
        sc.close()
        self.assertTrue(sess.is_open)
        self.assertEqual(cam.stopped, 0)

    def test_no_code_returns_empty_list_and_saves_nothing_without_dir(self):
        blank = [(np.full((480, 640, 3), 128, np.uint8), np.zeros((480, 640), np.float32), 0)]
        sc = QRScanner(camera=FakeCam(frames=blank))
        self.assertEqual(sc.scan("x", timeout=0.3, warmup=0), [])

    def test_own_camera_is_opened_once_and_closed_by_close(self):
        own = FakeCam(frames=self.frames())
        made = []
        fake_mod = NS(OrbbecCamera=lambda: made.append(own) or own)
        with mock.patch.dict(sys.modules, {"cube_pick.vision.live_tracker": fake_mod}):
            sc = QRScanner()
            sc.scan("a", timeout=5, warmup=0)
            sc.scan("b", timeout=5, warmup=0)
            self.assertEqual(len(made), 1)
            sc.close()
            sc.close()
        self.assertEqual(own.stopped, 1)


# ── Contract 2: choose_route / linear_chain_problem / settle ─────────────────────────────
ARGS = NS(approach_mm=60.0, clearance_mm=30.0, press_mm=3.0, lift_mm=100.0)


def grasp_at(x, y=0.0, z=300.0):
    tcp = np.array([x, y, z], float)
    return Grasp(tcp=tcp, R=np.eye(3), cups=tcp + [[-35.0, 0, 0], [35.0, 0, 0]], active=np.array([True, True]),
                 cup_labels=np.array([1, 1]), n_objects=1, score=1.0, terms={})


class RouteCell:
    """reachable() from a rule; the joint solution depends on the pose's yaw so 'turned 180' differs."""

    def __init__(self, blocked_x=()):
        self.blocked_x, self.calls = set(blocked_x), []

    def reachable(self, pose, ref=None):
        self.calls.append((list(pose), ref))
        if round(pose[0]) in self.blocked_x:
            return None
        R = pose_to_T(pose)[:3, :3]
        yaw = round(float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))), 3) % 360.0     # +-180 deg are the same
        return [yaw, -80.0, 90.0, -100.0, -90.0, 0.0]


class ChooseRoute(Quiet):
    def run_route(self, cell, grasps, now):
        lines = []
        out = pick_mod.choose_route(cell, grasps, ARGS, now, [0.0] * 6, None, say=lines.append)
        return out, lines

    def test_first_usable_grasp_after_an_unreachable_one(self):
        cell = RouteCell(blocked_x={999})
        out, lines = self.run_route(cell, [grasp_at(999), grasp_at(100)], [0.0, -80, 90, -100, -90, 0])
        index, g, wps, report = out
        self.assertEqual(index, 1)
        self.assertEqual(g.tcp[0], 100.0)
        self.assertEqual(set(wps), {"pre-grasp", "grasp", "lift"})
        self.assertIn("[IK] grasp #1: pre-grasp is unreachable", lines)
        self.assertIn("[IK] grasp #1: not usable; trying the next one", lines)
        self.assertTrue(any(l.startswith("[IK] grasp #2: largest joint change to pre-grasp 0 deg") for l in lines))
        self.assertEqual(lines[-1], "[ARM] whole-arm distance to the cubicle per move: " + " | ".join(report))
        self.assertTrue(report[0].startswith("whole-arm check off"))

    def test_turned_180_is_chosen_when_it_needs_less_wrist_motion(self):
        now = [170.0, -80, 90, -100, -90, 0]               # yaw 0 (as planned) is 170 deg away, turned (180) only 10
        out, lines = self.run_route(RouteCell(), [grasp_at(100)], now)
        _, g, _, _ = out
        self.assertAlmostEqual(g.R[0, 0], -1.0)            # the turned grasp
        self.assertTrue(any("(cups turned 180 deg: same grasp, less wrist motion)" in l for l in lines))

    def test_planned_grasp_is_kept_when_it_is_the_closer_one(self):
        out, lines = self.run_route(RouteCell(), [grasp_at(100)], [0.0, -80, 90, -100, -90, 0])
        self.assertAlmostEqual(out[1].R[0, 0], 1.0)
        self.assertFalse(any("turned" in l for l in lines))

    def test_none_reachable_returns_none(self):
        out, lines = self.run_route(RouteCell(blocked_x={100, 200}), [grasp_at(100), grasp_at(200)], [0.0] * 6)
        self.assertIsNone(out)
        self.assertEqual(sum("not usable; trying the next one" in l for l in lines), 2)

    def test_pre_grasp_is_solved_once_per_option(self):
        cell = RouteCell()
        self.run_route(cell, [grasp_at(100)], [0.0, -80, 90, -100, -90, 0])
        # one option for the grasp and one for the turned grasp; each solves its pre-grasp ONCE
        # (ref=None); the grasp / lift poses are solved with a reference
        self.assertEqual(sum(ref is None for _, ref in cell.calls), 2)

    def test_empty_grasp_list(self):
        out, _ = self.run_route(RouteCell(), [], [0.0] * 6)
        self.assertIsNone(out)


class LinearChain(unittest.TestCase):
    def test_messages_and_q_first(self):
        poses, names = [[0, 0, 0, 0, 0, 0]] * 3, ["a", "b", "c"]
        cell = RouteCell()
        self.assertIsNone(pick_mod.linear_chain_problem(cell, poses, names))
        n = len(cell.calls)
        cell.calls.clear()
        q = [0.0, -80, 90, -100, -90, 0]
        self.assertIsNone(pick_mod.linear_chain_problem(cell, poses, names, q_first=q))
        self.assertEqual(len(cell.calls), n - 1)           # the first pose was not solved again
        self.assertEqual(pick_mod.linear_chain_problem(RouteCell(blocked_x={0}), poses, names), "a is unreachable")
        cell.calls.clear()
        self.assertEqual(pick_mod.linear_chain_problem(cell, poses, names, q_first=None), "a is unreachable")
        self.assertEqual(cell.calls, [])                   # None = "known unreachable": not solved again
        self.assertIn("wrist singularity", pick_mod.linear_chain_problem(cell, poses, names, q_first=[0, 0, 0, 0, 2, 0]))
        flip = mock.Mock(side_effect=lambda p, ref=None: [0, 0, 0, 0, -90, 0] if ref is None else [100, 0, 0, 0, -90, 0])
        self.assertIn("configuration flip", pick_mod.linear_chain_problem(NS(reachable=flip), poses, names))


class SettleKwarg(Quiet):
    def setUp(self):
        super().setUp()
        sleeps = []
        p = mock.patch.object(pick_cube.time, "sleep", lambda s: sleeps.append(s))
        p.start()
        self.addCleanup(p.stop)
        self.sleeps = sleeps
        self.robot, self.cell = new_cell()

    pose = [400.0, -700.0, 400.0, 170.0, 15.0, 30.0]

    def test_default_still_settles_after_every_move(self):
        self.cell.move(self.pose, 10, "x")
        self.cell.move_ptp(self.pose, 10, "x")
        self.cell.wait_still()
        self.assertEqual(self.sleeps, [pick_cube.SETTLE_S] * 3)

    def test_settle_zero_returns_without_sleeping(self):
        self.cell.move(self.pose, 10, "x", settle=0)
        self.cell.move_ptp(self.pose, 10, "x", settle=0)
        self.cell.wait_still(settle=0)
        self.assertEqual(self.sleeps, [])
        self.assertEqual([m[0] for m in self.robot.moves], ["MoveL", "MoveJ"])   # the moves themselves still happen

    def test_custom_settle_and_default_read_at_call_time(self):
        self.cell.move(self.pose, 10, "x", settle=0.2)
        with mock.patch.object(pick_cube, "SETTLE_S", 0.25):
            self.cell.wait_still()
        self.assertEqual(self.sleeps, [0.2, 0.25])

    def test_still_waits_for_the_controller_motion_done(self):
        self.robot.motion_done = 0
        calls = []
        self.robot.GetRobotMotionDone = lambda: (0, (calls.append(1), 1 if len(calls) >= 3 else 0)[1])
        self.cell.wait_still(settle=0)
        self.assertEqual(len(calls), 3)
        self.assertEqual(self.sleeps, [0.05, 0.05])        # polling sleeps only, no settle


class Movers(Quiet):
    def test_defaults_do_not_settle_and_none_means_cell_default(self):
        moves = []
        cell = NS(move=lambda pose, vel, label, settle: moves.append(("lin", label, settle)),
                  move_ptp=lambda pose, vel, label, settle: moves.append(("ptp", label, settle)))
        watched = []

        class Fence_:
            def watch(self, label):
                class W:
                    def __enter__(s):
                        watched.append(("in", label))

                    def __exit__(s, *exc):
                        watched.append(("out", label))
                        return False
                return W()
        _, mv, home = pick_mod.make_movers(cell, NS(), Fence_(), NS(home_vel=20.0))
        mv("lin", [0] * 6, 10, "a")
        mv("ptp", [0] * 6, 10, "b")
        mv("lin", [0] * 6, 10, "grasp", settle=None)
        self.assertEqual(moves, [("lin", "a", 0.0), ("ptp", "b", 0.0), ("lin", "grasp", None)])
        self.assertEqual(watched[:2], [("in", "a"), ("out", "a")])          # every move is fence-watched
        with mock.patch.object(pick_mod, "go_home") as gh:
            home("h1")
            home("h2", settle=None)
        self.assertEqual([c.kwargs["settle"] for c in gh.call_args_list], [0.0, None])
        self.assertEqual(gh.call_args_list[0].args[2], 20.0)

    def test_without_fence_still_moves(self):
        moves = []
        cell = NS(move=lambda *a, **k: moves.append(a), move_ptp=lambda *a, **k: None)
        watch, mv, _ = pick_mod.make_movers(cell, NS(), None, NS(home_vel=20.0))
        mv("lin", [0] * 6, 10, "x")
        self.assertEqual(len(moves), 1)
        with watch("y"):
            pass


class StartAtHome(Quiet):
    def home_robot(self, far):
        r = FakeRobot(flange=pick_mod.HOME_POSE if not far else [v + (500 if i == 0 else 0)
                                                                 for i, v in enumerate(pick_mod.HOME_POSE)])
        return r

    def args(self, **kw):
        return NS(start_home=True, execute=True, home_vel=20.0, **kw)

    def test_disabled_and_already_home(self):
        home = mock.Mock()
        self.assertIsNone(pick_mod.start_at_home(NS(start_home=False), self.home_robot(True), home))
        self.assertIsNone(pick_mod.start_at_home(self.args(), self.home_robot(False), home))
        home.assert_not_called()

    def test_dry_run_measures_here(self):
        home = mock.Mock()
        args = NS(start_home=True, execute=False, home_vel=20.0)
        self.assertIsNone(pick_mod.start_at_home(args, self.home_robot(True), home))
        home.assert_not_called()
        self.assertIn("[DRY RUN]", self.out.getvalue())

    def test_confirmed_moves_home_keeping_the_settle(self):
        home = mock.Mock()
        with mock.patch("builtins.input", return_value="y"):
            self.assertIsNone(pick_mod.start_at_home(self.args(), self.home_robot(True), home))
        home.assert_called_once_with("home (start)", settle=None)

    def test_declined_returns_0(self):
        home = mock.Mock()
        with mock.patch("builtins.input", return_value="n"):
            self.assertEqual(pick_mod.start_at_home(self.args(), self.home_robot(True), home), 0)
        home.assert_not_called()

    def test_fence_stop_and_ctrl_c(self):
        robot = self.home_robot(True)
        with mock.patch("builtins.input", return_value="y"):
            self.assertEqual(pick_mod.start_at_home(self.args(), robot, mock.Mock(side_effect=FenceStop("wall"))), 1)
            robot.StopMotion = mock.Mock()
            self.assertEqual(pick_mod.start_at_home(self.args(), robot, mock.Mock(side_effect=KeyboardInterrupt)), 130)
        robot.StopMotion.assert_called_once()


class Startup(Quiet):
    def args(self, **kw):
        base = dict(execute=False, cam_tool=5, suction_tool=1, cam_yaw=0.0, use_tool_rotation=False, no_bin=True)
        return NS(**{**base, **kw})

    def test_dry_run_and_execute(self):
        for execute in (False, True):
            robot = FakeRobot()
            with mock.patch.object(pick_mod, "connect_robot", return_value=robot):
                r, cell, fence = pick_mod.startup(self.args(execute=execute))
            self.assertIs(r, robot)
            self.assertIsInstance(cell, Cell)
            self.assertIsNone(fence)                       # --no_bin: no live fence

    def test_active_fault_not_reset_aborts(self):
        robot = FakeRobot()
        robot.state.main_code = 1
        with mock.patch.object(pick_mod, "connect_robot", return_value=robot), \
                mock.patch("builtins.input", return_value="n"):
            with self.assertRaises(SystemExit) as cm:
                pick_mod.startup(self.args())
        self.assertIn("[ABORT]", str(cm.exception.code))

    def test_unreachable_home_raises(self):
        robot = FakeRobot()
        robot.ik = lambda pose, ref=None: (-1, None)
        with mock.patch.object(pick_mod, "connect_robot", return_value=robot):
            with self.assertRaises(RuntimeError):
                pick_mod.startup(self.args())


# ── Contract 3: raise before the scan / tilt ───────────────────────────────────────────
class RaiseForScan(Quiet):
    def setUp(self):
        super().setUp()
        self.robot, self.cell = new_cell()
        self.waits = []
        self.cell.wait_still = lambda *a, **k: self.waits.append(1)
        self.moves, self.say_lines = [], []

    def mv(self, kind, pose, vel, label):
        self.moves.append((kind, list(pose), vel, label))

    def run_raise(self, mm=100.0):
        return pick_qr.raise_for_scan(self.robot, self.cell, NS(qr_raise_mm=mm), self.mv, say=self.say_lines.append)

    def test_raises_straight_up_in_base_z_keeping_the_orientation(self):
        before = pose_to_T(self.cell.gripper_pose())
        self.assertEqual(self.run_raise(100.0), 100.0)
        (kind, pose, vel, label), = self.moves
        self.assertEqual((kind, vel), ("lin", VEL_LIFT))
        after = pose_to_T(pose)
        np.testing.assert_allclose(after[:3, 3] - before[:3, 3], [0.0, 0.0, 100.0], atol=1e-6)   # BASE Z only
        np.testing.assert_allclose(after[:3, :3], before[:3, :3], atol=1e-9)                     # same orientation
        self.assertEqual(self.say_lines, ["[QR] raising 100 mm before the scan / tilt"])
        self.assertEqual(self.robot.refs[-1], self.robot.joints)       # IK checked from the CURRENT joints
        self.assertEqual(len(self.waits), 1)                           # one settle before the scan

    def test_halves_when_the_full_raise_is_unreachable(self):
        self.robot.max_flange_z = self.robot.flange[2] + 60.0
        self.assertEqual(self.run_raise(100.0), 50.0)
        self.assertEqual(len(self.moves), 1)
        z0 = self.cell.gripper_pose()[2]
        self.assertAlmostEqual(self.moves[0][1][2], z0 + 50.0, places=6)
        self.assertEqual(len(self.say_lines), 2)
        self.assertIn("[QR] cannot raise 100 mm", self.say_lines[0])
        self.assertEqual(self.say_lines[1], "[QR] raising 50 mm before the scan / tilt")

    def test_skips_with_a_warning_when_nothing_is_reachable(self):
        self.robot.max_flange_z = self.robot.flange[2] + 10.0
        self.assertEqual(self.run_raise(100.0), 0.0)
        self.assertEqual(self.moves, [])
        self.assertTrue(self.say_lines[0].startswith("[QR] cannot raise 100 mm"))
        self.assertTrue(self.say_lines[1].startswith("[QR] cannot raise 50 mm"))
        self.assertEqual(len(self.waits), 1)               # the scan still follows: still settle once

    def test_zero_and_negative_are_off(self):
        for mm in (0.0, -5.0):
            self.assertEqual(self.run_raise(mm), 0.0)
        self.assertEqual(self.moves, [])
        self.assertEqual(self.say_lines, [])
        self.assertEqual(self.robot.refs, [])              # not even an IK call
        self.assertEqual(len(self.waits), 2)
        self.assertEqual(pick_qr.raise_for_scan(self.robot, self.cell, NS(), self.mv), 0.0)   # attribute missing = off

    def test_a_configuration_flip_counts_as_unreachable(self):
        def ik(pose, ref=None):
            if ref is None:
                return 0, list(self.robot.joints)
            jump = 90.0 if pose[2] > self.robot.flange[2] + 60.0 else 5.0
            return 0, [self.robot.joints[0] + jump] + self.robot.joints[1:]
        self.robot.ik = ik
        self.assertEqual(self.run_raise(100.0), 50.0)

    def test_wrist_singularity_counts_as_unreachable(self):
        self.robot.ik = lambda pose, ref=None: (0, [10.0, -80.0, 90.0, -100.0, 2.0, 0.0])
        self.assertEqual(self.run_raise(100.0), 0.0)
        self.assertIn("wrist singularity", self.say_lines[0])

    def test_move_errors_are_not_swallowed(self):
        def boom(*a):
            raise FenceStop("wall")
        with self.assertRaises(FenceStop):
            pick_qr.raise_for_scan(self.robot, self.cell, NS(qr_raise_mm=100.0), boom, say=lambda *_: None)

    def test_through_the_real_mover_the_move_runs_without_settle(self):
        """raise_for_scan -> make_movers' mv -> Cell.move: MoveL with the IK joints, no settle sleep inside the move."""
        sleeps = []
        del self.cell.wait_still                           # the real wait_still again
        with mock.patch.object(pick_cube.time, "sleep", lambda s: sleeps.append(s)):
            _, mv, _ = pick_mod.make_movers(self.cell, self.robot, None, NS(home_vel=20.0))
            self.assertEqual(pick_qr.raise_for_scan(self.robot, self.cell, NS(qr_raise_mm=80.0), mv,
                                                    say=lambda *_: None), 80.0)
        self.assertEqual(self.robot.moves[0][0], "MoveL")
        self.assertEqual(sleeps, [pick_cube.SETTLE_S])     # exactly one settle (raise_for_scan's own)


class RunFlows(Quiet):
    """run() and run_qr() end to end on the fake robot + fake camera (the refactored paths hardware
    would otherwise be the only test of): planned moves, the raise before the scan, the settle policy."""

    def setUp(self):
        super().setUp()
        self.sleeps = []
        self.robot = FakeRobot()
        self.scans = []                                    # (label, moves so far) at every QR scan
        self.found_at = "after lift"
        self.home_qr = []                                  # what the QR webcam sees in the home view
        for p in (mock.patch.object(pick_cube.time, "sleep", lambda s: self.sleeps.append(s)),
                  mock.patch("builtins.input", return_value="y"),
                  mock.patch.object(pick_mod, "connect_robot", return_value=self.robot),
                  mock.patch("suction_pick.vision.qr.QRScanner", self.scanner_class()),
                  mock.patch.object(pick_qr, "make_qr_camera", lambda args: pick_qr.LazyQRCamera(
                      args.qr_camera, factory=self.fail_open)),
                  mock.patch.object(camera_mod, "_open_orbbec", lambda: FakeCam(frames=self.home_frames()))):
            p.start()
            self.addCleanup(p.stop)

    @staticmethod
    def fail_open(index):
        raise AssertionError("a test tried to open the real QR webcam")

    def home_frames(self):
        return [(np.full((48, 64, 3), 90, np.uint8), np.full((48, 64), 0.8, np.float32), 0)]

    def scanner_class(self):
        test = self

        class FakeScanner:
            def __init__(self, save_dir=None, camera=None):
                pass

            def scan(self, label, timeout=3.0, warmup=5):
                if label == "home image":                   # the QR webcam, before the pick
                    return list(test.home_qr)
                test.scans.append((label, list(test.robot.moves)))
                return ["BOX-1"] if label == test.found_at else []

            def close(self):
                pass
        return FakeScanner

    def args(self, **kw):
        base = dict(no_bin=True, start_home=False, execute=True, home_wait=2.0, vacuum_wait=0.5)
        return cli.pick_defaults_args(**{**base, **kw})

    def plan_fn(self, *image):
        return [grasp_at(350.0, -700.0, 300.0)]

    def moves(self, kind=None):
        return [m for m in self.robot.moves if m[0] != "DO" and (kind is None or m[0] == kind)]

    def settles(self):
        return sum(1 for s in self.sleeps if s == pick_cube.SETTLE_S)

    def test_pick_executes_and_settles_only_before_the_capture_and_in_the_grasp(self):
        self.assertEqual(pick_mod.run(self.args(), self.plan_fn), 0)
        self.assertEqual([m[0] for m in self.moves()], ["MoveJ", "MoveL", "MoveL", "MoveJ"])   # hover, grasp, lift, home
        self.assertEqual(self.settles(), 2)                # capture at the start + the grasp (cups seal)
        self.assertEqual([(m[1], m[2]) for m in self.robot.moves if m[0] == "DO"],
                         [(0, 0), (1, 0), (0, 1), (0, 0), (1, 1), (1, 0)])    # off, hover: on, release pulse at home
        self.assertIn("detection of the parcel", self.out.getvalue())     # the user's countdown is still there
        self.assertEqual(sum(1 for s in self.sleeps if s == 1), 20)       # ... and still 20 s long

    def test_pick_dry_run_moves_nothing(self):
        self.assertEqual(pick_mod.run(self.args(execute=False), self.plan_fn), 0)
        self.assertEqual(self.robot.moves, [])
        self.assertIn("[DRY RUN] Nothing moved", self.out.getvalue())

    def test_pick_with_no_grasp_and_no_route(self):
        self.assertEqual(pick_mod.run(self.args(), lambda *a: []), 1)
        self.assertIn("[PLAN] No grasp found.", self.out.getvalue())
        orig = self.robot.ik
        self.robot.ik = lambda pose, ref=None: (-1, None) if pose[2] < 500 else orig(pose, ref)   # the bin is out of reach
        self.assertEqual(pick_mod.run(self.args(), self.plan_fn), 1)
        self.assertIn("[PLAN] None of the grasps is reachable from here.", self.out.getvalue())

    def test_qr_raises_after_the_lift_and_before_the_first_scan(self):
        self.assertEqual(pick_qr.run_qr(self.args(qr_raise_mm=100.0), self.plan_fn), 0)
        kinds = [m[0] for m in self.moves()]
        self.assertEqual(kinds, ["MoveJ", "MoveL", "MoveL", "MoveL", "MoveJ"])   # hover, grasp, lift, RAISE, home
        lift, raised = self.moves()[2][1], self.moves()[3][1]
        self.assertAlmostEqual(raised[2] - lift[2], 100.0, places=6)             # straight up in base Z
        np.testing.assert_allclose(pose_to_T(raised)[:3, :3], pose_to_T(lift)[:3, :3], atol=1e-9)
        self.assertEqual(len(self.scans), 1)
        self.assertEqual(self.scans[0][0], "after lift")
        self.assertEqual([m[0] for m in self.scans[0][1] if m[0] != "DO"], kinds[:4])   # raised BEFORE the scan
        self.assertEqual(self.settles(), 3)                # capture + grasp + one settle before the scan
        self.assertIn("[QR] raising 100 mm before the scan / tilt", self.out.getvalue())

    def test_qr_search_turns_j6_then_j5_only_after_the_raise(self):
        self.found_at = "never"
        self.assertEqual(pick_qr.run_qr(self.args(qr_raise_mm=60.0), self.plan_fn), 2)    # picked, no code seen
        kinds = [m[0] for m in self.moves()]
        self.assertEqual(kinds, ["MoveJ", "MoveL", "MoveL", "MoveL", "MoveJ", "MoveJ", "MoveJ"])
        self.assertEqual([s[0] for s in self.scans], ["after lift", "after J6", "after J5"])
        self.assertEqual([len(self.moves_before(s)) for s in self.scans], [4, 5, 6])    # raise, J6, J5, each before its scan
        self.assertEqual(self.settles(), 5)                # capture + grasp + raise + the J6 and J5 moves

    def moves_before(self, scan):
        return [m for m in scan[1] if m[0] != "DO"]

    def test_raise_off_scans_right_after_the_lift(self):
        self.assertEqual(pick_qr.run_qr(self.args(qr_raise_mm=0.0), self.plan_fn), 0)
        self.assertEqual([m[0] for m in self.moves()], ["MoveJ", "MoveL", "MoveL", "MoveJ"])
        self.assertEqual(len(self.moves_before(self.scans[0])), 3)
        self.assertEqual(self.settles(), 3)                # the settle before the scan is still there

    def test_unreachable_raise_is_skipped_without_aborting_the_pick(self):
        orig = self.robot.ik

        def ik(pose, ref=None):
            return (-1, None) if ref is not None and len(self.moves()) >= 3 else orig(pose, ref)
        self.robot.ik = ik                                 # IK from a reference fails once the lift is done
        self.assertEqual(pick_qr.run_qr(self.args(qr_raise_mm=100.0), self.plan_fn), 0)
        self.assertEqual([m[0] for m in self.moves()], ["MoveJ", "MoveL", "MoveL", "MoveJ"])
        self.assertIn("[QR] cannot raise 100 mm", self.out.getvalue())
        self.assertIn("[QR] cannot raise 50 mm", self.out.getvalue())

    def test_code_already_read_at_home_means_no_raise_and_no_scan(self):
        self.home_qr = ["BOX-9"]
        self.assertEqual(pick_qr.run_qr(self.args(qr_raise_mm=100.0, qr_home_check=True), self.plan_fn), 0)
        self.assertEqual([m[0] for m in self.moves()], ["MoveJ", "MoveL", "MoveL", "MoveJ"])
        self.assertEqual(self.scans, [])
        self.assertEqual(self.settles(), 2)
        self.assertIn("already read before the pick", self.out.getvalue())

    def test_qr_dry_run_mentions_the_raise_and_moves_nothing(self):
        self.assertEqual(pick_qr.run_qr(self.args(execute=False, qr_raise_mm=75.0), self.plan_fn), 0)
        self.assertEqual(self.robot.moves, [])
        self.assertIn("raise 75 mm straight up", self.out.getvalue())


class QRCameraWiring(Quiet):
    """QR codes come from the QR webcam only (/dev/video2 by default), opened lazily, closed by its owner."""

    class Cam:
        def __init__(self, frames):
            self.frames, self.stopped = list(frames), False

        def read(self):
            return (self.frames.pop(0) if self.frames else self.frames_last, None, 0)

        def stop(self):
            self.stopped = True

        close = stop

    def test_option_default_2_on_pick(self):
        self.assertEqual(cli.pick_defaults_args().qr_camera, -1)
        self.assertEqual(cli.build_parser().parse_args(["pick", "--qr_camera", "4"]).qr_camera, 4)

    def test_lazy_camera_opens_on_first_read_with_the_index_and_closes_once(self):
        opened, cams = [], []

        def factory(i):
            opened.append(i)
            cams.append(self.Cam([]))
            cams[-1].frames_last = "frame"
            return cams[-1]
        lazy = pick_qr.LazyQRCamera(7, factory=factory)
        self.assertEqual(opened, [])
        lazy.read(); lazy.read()
        self.assertEqual(opened, [7])
        lazy.close(); lazy.close()
        self.assertTrue(cams[0].stopped)

    def test_read_home_qr_uses_the_given_camera_and_leaves_it_open(self):
        cam = self.Cam([])
        cam.frames_last = make_qr("BOX-3")
        self.assertEqual(pick_qr.read_home_qr(cam, say=lambda *_: None), ["BOX-3"])
        self.assertFalse(cam.stopped)

    def test_missing_webcam_gives_no_code_not_a_crash(self):
        def boom(i):
            raise RuntimeError("QR camera: cannot open /dev/video9")
        said = []
        lazy = pick_qr.LazyQRCamera(9, factory=boom)
        self.assertEqual(pick_qr.read_home_qr(lazy, say=said.append), [])
        self.assertIn("not usable", said[0])

    def test_adaptive_plan_default_reader_uses_make_qr_camera_and_closes_it(self):
        cam = self.Cam([])
        cam.frames_last = make_qr("BOX-5")
        a, st = cli.pick_defaults_args(qr_camera=6), {}
        with mock.patch.object(pick_qr, "make_qr_camera", lambda args: cam) as _:
            pick_qr.adaptive_plan(lambda *x: ["g"], a, st, say=lambda *_: None)(None, None, None, None, None)
        self.assertEqual(st["qr"], ["BOX-5"])
        self.assertTrue(cam.stopped)


class AdaptiveRestore(Quiet):
    def args(self):
        return NS(level_tol=5.0, min_height=8.0, max_table_tilt=3.0)

    def relaxed_plan(self, a):
        def plan(*x):
            if a.max_table_tilt < 6:
                raise SystemExit("[ABORT] The table differs by 5.5 deg from the board")
            return ["g"]
        return plan

    def test_default_keeps_the_relaxed_values(self):
        a = self.args()
        pick_qr.adaptive_plan(self.relaxed_plan(a), a, {}, say=lambda *_: None, qr_reader=list)(
            None, None, None, None, None)
        self.assertEqual(a.max_table_tilt, 6.0)

    def test_restore_puts_the_strict_values_back(self):
        a = self.args()
        out = pick_qr.adaptive_plan(self.relaxed_plan(a), a, {}, say=lambda *_: None, restore=True,
                                    qr_reader=list)(None, None, None, None, None)
        self.assertEqual(out, ["g"])
        self.assertEqual((a.level_tol, a.min_height, a.max_table_tilt), (5.0, 8.0, 3.0))

    def test_restore_also_when_plan_raises(self):
        a = self.args()

        def bad(*x):
            raise SystemExit("[ABORT] something else")
        with self.assertRaises(SystemExit):
            pick_qr.adaptive_plan(bad, a, {}, say=lambda *_: None, restore=True,
                                  qr_reader=list)(None, None, None, None, None)
        self.assertEqual((a.level_tol, a.min_height, a.max_table_tilt), (5.0, 8.0, 3.0))


# ── workcell / fence ────────────────────────────────────────────────────────────────────
class WorkcellForArgs(unittest.TestCase):
    def test_override_beats_the_saved_bin(self):
        mine = {"corners_base": np.zeros((4, 3)), "normal_base": np.array([0, 0, 1.0]), "size_mm": [1, 1]}
        with mock.patch.object(workcell, "load", side_effect=AssertionError("bin.json read")):
            self.assertIs(workcell.for_args(NS(bin_override=mine)), mine)

    def test_without_override_the_saved_bin_is_loaded(self):
        sentinel = {"saved": True}
        with mock.patch.object(workcell, "load", return_value=sentinel):
            self.assertIs(workcell.for_args(NS(bin_override=None)), sentinel)
            self.assertIs(workcell.for_args(NS()), sentinel)            # attribute missing = no override
        with mock.patch.object(workcell, "load", return_value=None):
            self.assertIsNone(workcell.for_args(NS()))

    def test_make_arm_walls_and_fence_use_the_override(self):
        bin_ = {"corners_base": np.array([[0, 0, 300.0], [400, 0, 300], [400, 300, 300], [0, 300, 300]]),
                "normal_base": np.array([0, 0, 1.0]), "size_mm": [400, 300], "floor_z": None}
        args = NS(no_bin=False, no_arm_check=False, bin_override=bin_, bin_height=100.0)
        with mock.patch.object(workcell, "load", side_effect=AssertionError("bin.json read")), \
                mock.patch("suction_pick.robot.arm.model_error", return_value=0.0):
            walls = pick_mod.make_arm_walls(object(), args)
        self.assertIsNotNone(walls)
        self.assertGreater(walls[:, 2].max(), 300.0)       # the walls stand on the override's board (z 300 + 100)

    def test_inside_mask_is_silent(self):
        bin_ = {"corners_base": np.array([[0, 0, 0.0], [10, 0, 0], [10, 10, 0], [0, 10, 0]])}
        pts = np.zeros((2, 2, 3))
        pts[..., 0], pts[..., 1] = [[5, 50], [5, 5]], [[5, 5], [5, 50]]
        buf = io.StringIO()
        with mock.patch("sys.stdout", buf):
            mask = workcell.inside_mask(bin_, pts)
        self.assertEqual(mask.tolist(), [[True, False], [True, False]])
        self.assertEqual(buf.getvalue(), "")


class StopMotionAndFence(Quiet):
    def serve(self):
        calls = []
        srv = xmlrpc.server.SimpleXMLRPCServer(("127.0.0.1", 0), logRequests=False, allow_none=True)
        srv.register_function(lambda: calls.append(threading.current_thread().name) or 0, "StopMotion")
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        self.addCleanup(lambda: (srv.shutdown(), srv.server_close()))
        return srv.server_address[1], calls

    def test_stop_motion_reaches_the_controller_from_any_thread(self):
        port, calls = self.serve()
        self.assertTrue(stop_motion("127.0.0.1", timeout=2.0, retries=3, port=port))
        res = []
        t = threading.Thread(target=lambda: res.append(stop_motion("127.0.0.1", port=port)))
        t.start()
        t.join(5)
        self.assertEqual(res, [True])
        self.assertEqual(len(calls), 2)

    def test_stop_motion_reports_failure(self):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()                                           # nothing listens here
        self.assertFalse(stop_motion("127.0.0.1", timeout=0.5, retries=2, port=port))

    def test_fence_default_stop_is_stop_motion_on_its_ip(self):
        f = Fence(None, "10.1.2.3", np.zeros((1, 3)), {}, 0.0, np.eye(4))
        with mock.patch.object(fence_mod, "stop_motion", return_value=True) as sm:
            self.assertTrue(f._stop())
        sm.assert_called_once_with("10.1.2.3")

    def test_fence_stop_fn_is_called_when_a_wall_is_hit(self):
        stops = []
        robot = NS(robot_state_pkg=NS(flange_cur_pos=[0.0] * 6, jt_cur_pos=[0.0] * 6))
        f = Fence(robot, "ip", np.zeros((1, 3)), {}, 0.0, np.eye(4), margin=10.0, stop_fn=lambda: stops.append(1) or True)
        f.clearance = lambda pose: (1.0, "cups", np.zeros(3))
        with self.assertRaises(FenceStop):
            with f.watch("move"):
                threading.Event().wait(0.1)
        self.assertGreaterEqual(len(stops), 1)
        self.assertIn("StopMotion sent", self.out.getvalue())


# ── CLI / outputs ──────────────────────────────────────────────────────────────────────
class PruneOutputs(Quiet):
    def test_qr_folders_keep_newest_20_runs_keep_5(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for d in range(1, 26):
                (root / f"qr_202601{d:02d}_120000").mkdir()
            for d in range(1, 8):
                (root / f"pick_202601{d:02d}_120000").mkdir()
            (root / "demo_20260108_120000").mkdir()
            (root / "keepme").mkdir()
            (root / "qr_notes.txt").write_text("x")
            protect = root / "pick_20260101_120000"
            with mock.patch.object(cli, "OUT_ROOT", root):
                removed = cli.prune_outputs(protect=[protect])
            names = sorted(p.name for p in root.iterdir())
            qr = [n for n in names if n.startswith("qr_2")]
            self.assertEqual(len(qr), 20)
            self.assertEqual(qr[0], "qr_20260106_120000")  # the 5 oldest went
            runs = [n for n in names if n.startswith(("pick_", "demo_"))]
            self.assertEqual(runs, ["demo_20260108_120000", "pick_20260101_120000", "pick_20260104_120000",
                                    "pick_20260105_120000", "pick_20260106_120000", "pick_20260107_120000"])
            self.assertIn("pick_20260101_120000", names)   # protected although old
            self.assertNotIn("pick_20260102_120000", names)
            self.assertNotIn("pick_20260103_120000", names)
            self.assertIn("keepme", names)
            self.assertIn("qr_notes.txt", names)
            self.assertEqual(len(removed), 5 + 2)          # 5 qr + (8 runs - 5 kept - 1 protected = 2) runs
            self.assertIn("older QR folder(s); keeping the newest 20", self.out.getvalue())
            self.assertIn("older run folder(s); keeping the newest 5", self.out.getvalue())

    def test_nothing_to_do(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(cli, "OUT_ROOT", Path(tmp)):
                self.assertEqual(cli.prune_outputs(), [])
        with mock.patch.object(cli, "OUT_ROOT", Path(tmp) / "missing"):
            self.assertEqual(cli.prune_outputs(), [])


class Parser(Quiet):
    def test_qr_raise_mm_on_pick(self):
        p = cli.build_parser()
        self.assertEqual(p.parse_args(["pick"]).qr_raise_mm, 100.0)
        self.assertEqual(p.parse_args(["pick", "--qr_raise_mm", "40"]).qr_raise_mm, 40.0)
        self.assertEqual(p.parse_args(["pick", "--qr_raise_mm", "0"]).qr_raise_mm, 0.0)

    def test_qr_options_keep_the_run_qr_defaults(self):
        a = cli.build_parser().parse_args(["pick"])
        self.assertEqual((a.qr_j6_deg, a.qr_j5_deg, a.qr_timeout, a.qr_vel, a.home_wait, a.qr_search_always),
                         (90.0, 90.0, 3.0, 15.0, 20.0, False))

    def test_pick_defaults_args(self):
        a = cli.pick_defaults_args()
        self.assertEqual((a.execute, a.bin_height, a.vacuum_do, a.frame_name, a.bin_override),
                         (False, 210.0, [0], "robot base frame", None))
        b = cli.pick_defaults_args(execute=True, bin_height=150.0, qr_raise_mm=0.0, bin_override={"x": 1})
        self.assertEqual((b.execute, b.bin_height, b.qr_raise_mm, b.bin_override), (True, 150.0, 0.0, {"x": 1}))
        with self.assertRaises(TypeError):
            cli.pick_defaults_args(bin_hight=150.0)       # a typo is an error, not a silent new attribute

    def test_params_apply_to_a_pick_namespace(self):
        from suction_pick.app import params
        a = cli.pick_defaults_args()
        params.apply_to_args(a, params.validate({"raise_mm": 55.0, "home_wait_s": 3.0}))
        self.assertEqual((a.qr_raise_mm, a.home_wait), (55.0, 3.0))

    def test_every_command_still_parses(self):
        p = cli.build_parser()
        for cmd in ("demo", "plan", "pick", "sim"):
            self.assertEqual(p.parse_args([cmd]).bin_height, 210.0)
        for cmd in ("bin", "calibrate"):
            p.parse_args([cmd])
        a = p.parse_args(["pick", "--no_home", "--no_start_home", "--execute"])
        self.assertEqual((a.home, a.start_home, a.execute), (False, False, True))

    def test_bin_height_help_states_the_real_default(self):
        buf = io.StringIO()
        with mock.patch("sys.stdout", buf), self.assertRaises(SystemExit):
            cli.build_parser().parse_args(["pick", "--help"])
        text = " ".join(buf.getvalue().split())
        m = re.search(r"--bin_height BIN_HEIGHT (.*?) --no_bin", text)
        self.assertIsNotNone(m)
        self.assertIn("default 210", m.group(1))
        self.assertNotIn("default 100", m.group(1))
        self.assertIn("--qr_raise_mm", text)


class RunQr(unittest.TestCase):
    """run_qr.py is a script: check it compiles (it once had `import sys+`) and exposes the options."""

    def test_compiles(self):
        src = (REPO / "suction_pick" / "run_qr.py").read_text()
        compile(src, "run_qr.py", "exec")

    def test_help_lists_qr_raise_mm_and_exits_cleanly(self):
        res = subprocess.run([sys.executable, str(REPO / "suction_pick" / "run_qr.py"), "--help"],
                             capture_output=True, text=True, timeout=120, cwd=str(REPO))
        self.assertEqual(res.returncode, 0, res.stderr[-500:])
        self.assertIn("--qr_raise_mm", res.stdout)
        self.assertIn("--qr_j6_deg", res.stdout)
        self.assertIn("--execute", res.stdout)

    def test_unknown_option_is_rejected(self):
        res = subprocess.run([sys.executable, str(REPO / "suction_pick" / "run_qr.py"), "--no_such_option"],
                             capture_output=True, text=True, timeout=120, cwd=str(REPO))
        self.assertEqual(res.returncode, 2)


class MakePlanFn(Quiet):
    def setUp(self):
        super().setUp()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for p in (mock.patch.object(cli, "OUT_ROOT", self.root),
                  mock.patch.object(cli, "stamp", lambda: "20260101_000000"),
                  mock.patch.object(cli, "save_capture", lambda *a, **k: None),
                  mock.patch("suction_pick.robot.calibrate.CALIB_FILE", self.root / "none.json")):
            p.start()
            self.addCleanup(p.stop)

    def surface(self, tilt_deg=0.0):
        t = np.radians(tilt_deg)
        return NS(stats={"graspable": 7}, table=(np.array([np.sin(t), 0.0, np.cos(t)]), 0.0))

    def args(self, **kw):
        return NS(**{**dict(max_table_tilt=3.0, execute=False), **kw})

    def test_last_holds_the_overlay_and_stats_of_the_latest_call(self):
        fn = cli.make_plan_fn(self.args())
        self.assertEqual(fn.last, {"overlay": None, "stats": {}})
        with mock.patch.object(cli, "run_pipeline", return_value=(self.surface(), ["g1", "g2"], {})):
            self.assertEqual(fn(None, None, None, None, None), ["g1", "g2"])
        self.assertEqual(fn.last["overlay"], self.root / "pick_20260101_000000" / "overlay.png")
        self.assertEqual(fn.last["stats"], {"graspable": 7, "n_grasps": 2})
        first = fn.last
        with mock.patch.object(cli, "run_pipeline", return_value=(self.surface(), [], {})):
            fn(None, None, None, None, None)
        self.assertIsNot(fn.last, first)                   # replaced, not mutated (read from another thread)
        self.assertEqual(fn.last["stats"]["n_grasps"], 0)

    def test_failure_does_not_leave_the_previous_overlay(self):
        fn = cli.make_plan_fn(self.args())
        with mock.patch.object(cli, "run_pipeline", return_value=(self.surface(), ["g"], {})):
            fn(None, None, None, None, None)
        with mock.patch.object(cli, "run_pipeline", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                fn(None, None, None, None, None)
        self.assertEqual(fn.last, {"overlay": None, "stats": {}})

    def test_tilted_table_aborts_only_when_executing(self):
        with mock.patch.object(cli, "run_pipeline", return_value=(self.surface(20.0), ["g"], {})):
            self.assertEqual(cli.make_plan_fn(self.args())(None, None, None, None, None), ["g"])   # dry run: warning
            self.assertIn("[WARNING]", self.out.getvalue())
            fn = cli.make_plan_fn(self.args(execute=True))
            with self.assertRaises(SystemExit) as cm:
                fn(None, None, None, None, None)
        self.assertIn("table differs", str(cm.exception.code))
        self.assertIsNotNone(fn.last["overlay"])           # the image of the failed plan is still available


if __name__ == "__main__":
    unittest.main()
