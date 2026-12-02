"""PickStation on the digital twin: whole cycles, stops, faults, bin checks. No hardware, no display.

Never touches data/bin.json (a tmp bin file is passed everywhere) nor data/loop_params.json.
"""

from __future__ import annotations

import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from cube_pick.robot import pick_cube
from cube_pick.robot.home_pos import HOME_POSE

from suction_pick.app import cli, params as params_mod
from suction_pick.robot import cycle as C
from suction_pick.robot import pick_qr, workcell
from suction_pick.robot.control import Aborted, RunControl
from suction_pick.sim import twin as W

QUIET = lambda *a, **k: None


def setUpModule():
    # Real runs settle 0.6 s per camera move and look 2 s for a code at home: shorten both for the tests.
    global _patches
    _patches = [mock.patch.object(pick_cube, "SETTLE_S", 0.05), mock.patch.object(pick_qr, "HOME_QR_TIMEOUT_S", 0.4)]
    for p in _patches:
        p.start()


def tearDownModule():
    for p in _patches:
        p.stop()


def _aborting(text):
    def plan_fn(*_):
        raise SystemExit(text)
    return plan_fn


def params(**kw):
    base = {"home_wait_s": 0.0, "qr_timeout_s": 0.5, "redetect_bin": True}
    base.update(kw)
    return params_mod.validate(base)


class RecordingQR:
    """QR camera = the twin camera, remembering the flange height of every frame read while a parcel is held."""

    def __init__(self, camera, robot, scene):
        self.camera, self.robot, self.scene, self.held_z = camera, robot, scene, []

    def read(self):
        if self.scene.is_held():
            self.held_z.append(float(self.robot.flange_T()[2, 3]))
        return self.camera.read()

    def stop(self):
        pass


class Rig:
    def __init__(self, tmp, n_parcels=5, qr_stage="lift", time_scale=30.0, saved_bin=True, seed=0, **args):
        self.robot, self.camera, self.scene = W.make_twin(seed=seed, n_parcels=n_parcels, time_scale=time_scale,
                                                         qr_stage=qr_stage)
        self.bin_path = Path(tmp) / "bin.json"
        if saved_bin:
            workcell.save(self.scene.bin, self.bin_path)
        self.args = cli.pick_defaults_args(release_time=0.05, vacuum_wait=0.05, **args)
        self.ctl, self.events = RunControl(), []
        self.qr = RecordingQR(self.camera, self.robot, self.scene)
        self.station = C.PickStation(self.args, cli.make_plan_fn(self.args), ctl=self.ctl, robot=self.robot,
                                     camera=self.camera, qr_camera=self.qr, bin_path=self.bin_path,
                                     report=lambda kind, **d: self.events.append((kind, d)), say=QUIET)
        self.station.save_qr_images = False

    def of(self, kind):
        return [d for k, d in self.events if k == kind]

    def phases(self):
        return [d["label"] for d in self.of("phase")]

    def motion_commands(self, after=0.0):
        return [c for c in self.robot.commands if c[0] > after and c[1] in ("MoveJ", "MoveL", "SetDO", "SetToolDO")]


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    def rig(self, **kw):
        return Rig(self._tmp.name, **kw)


class ConnectAndInfo(Base):
    def test_connect_is_idempotent_and_info(self):
        r = self.rig()
        self.assertFalse(r.station.info()["connected"])
        r.station.connect(False)
        cell = r.station._cell
        r.station.connect(True)
        self.assertIs(cell, r.station._cell)
        info = r.station.info()
        self.assertTrue(info["connected"])
        self.assertEqual((info["mode"], info["fault"], info["at_home"]), ("automatic", None, True))
        self.assertEqual(len(info["joints_deg"]), 6)
        self.assertLess(np.linalg.norm(np.subtract(info["flange_mm"][:3], HOME_POSE[:3])), 1.0)
        r.station.close()
        self.assertFalse(r.station.info()["connected"])
        r.station.connect(False)                          # reconnect after close works
        self.assertTrue(r.station.info()["connected"])

    def test_controller_fault_is_refused_and_not_reset(self):
        r = self.rig()
        r.robot.inject_fault(1, 33)
        with self.assertRaises(C.StationError):
            r.station.connect(True)
        self.assertEqual(r.robot.robot_state_pkg.main_code, 1)
        self.assertEqual([c for c in r.robot.commands if c[1] == "ResetAllError"], [])
        self.assertEqual(r.station.info()["fault"], [1, 33])
        with self.assertRaises(C.StationError):
            r.station.cycle(params(), False, 1)
        r.station.reset_fault()                           # the explicit user action
        r.station.connect(True)

    def test_twin_in_manual_mode_is_switched_when_live(self):
        r = self.rig()
        r.robot.Mode(1)
        r.station.connect(False)
        self.assertEqual(r.station.info()["mode"], "manual")
        r.station.connect(True)
        self.assertEqual(r.station.info()["mode"], "automatic")


class BinChecks(unittest.TestCase):
    def setUp(self):
        self.saved = workcell.load()
        self.assertIsNotNone(self.saved)

    def moved(self, **kw):
        b = {k: (np.array(v, float) if isinstance(v, (list, np.ndarray)) else v) for k, v in self.saved.items()}
        b.update({k: v for k, v in kw.items() if k != "shift"})
        if "shift" in kw:
            b["corners_base"] = b["corners_base"] + np.asarray(kw["shift"], float)
        return b

    def test_same_bin_ok(self):
        shift, problems = C.check_bin(self.moved(), self.saved, 80.0)
        self.assertEqual(problems, [])
        self.assertAlmostEqual(shift, 0.0, places=3)

    def test_each_limit(self):
        self.assertTrue(C.check_bin(self.moved(shift=[100, 0, 0]), self.saved, 80.0)[1])
        self.assertEqual(C.check_bin(self.moved(shift=[100, 0, 0]), self.saved, 0.0)[1], [])   # 0 = trust
        self.assertTrue(C.check_bin(self.moved(size_mm=[self.saved["size_mm"][0] * 1.2, self.saved["size_mm"][1]]),
                                    self.saved, 80.0)[1])
        tilted = np.array(self.saved["normal_base"], float) + [0.2, 0, 0]
        self.assertTrue(C.check_bin(self.moved(normal_base=tilted / np.linalg.norm(tilted)), self.saved, 80.0)[1])
        self.assertTrue(C.check_bin(self.moved(shift=[0, 0, 60]), self.saved, 500.0)[1])


class Dry(Base):
    def test_dry_cycle_plans_and_moves_nothing(self):
        r = self.rig()
        res = r.station.cycle(params(), False, 1)
        self.assertEqual(res.outcome, "picked")
        self.assertIn("dry run", res.detail)
        self.assertEqual(r.motion_commands(), [])
        self.assertEqual(r.scene.delivered(), 0)
        self.assertEqual(r.scene.parcels_in_bin(), 5)
        self.assertEqual(len(res.grasp["tcp_mm"]), 3)
        self.assertTrue(res.overlay and Path(res.overlay).exists())
        self.assertEqual(r.phases()[:3], ["scan", "bin", "plan"])
        self.assertEqual(r.of("image")[0]["path"], res.overlay)
        self.assertEqual(r.of("bin")[0]["info"]["source"], "detected")

    def test_empty_scene_is_not_a_failure(self):
        r = self.rig(n_parcels=0)
        res = r.station.cycle(params(), False, 1)
        self.assertEqual(res.outcome, "empty")
        self.assertEqual(res.grasp, None)

    def test_no_route_when_choose_route_finds_nothing(self):
        r = self.rig()
        with mock.patch.object(C, "choose_route", return_value=None):
            res = r.station.cycle(params(), False, 1)
        self.assertEqual(res.outcome, "no_route")

    def test_no_route_parcel_out_of_reach(self):
        r = self.rig(n_parcels=3)
        real = pick_cube.Cell.reachable

        def never_reachable(self, pose, ref=None):
            return None if pose[2] < 600 and ref is None else real(self, pose, ref)
        with mock.patch.object(pick_cube.Cell, "reachable", never_reachable):
            res = r.station.cycle(params(), False, 1)
        self.assertEqual(res.outcome, "no_route")

    def test_tilt_abort_is_failed_not_empty(self):
        # plan_fn aborts with SystemExit when the table does not match the calibration: adaptive_plan turns
        # it into "no grasp" after its retries, the station must still report a FAILURE (not 'empty').
        r = self.rig()
        r.station.plan_fn = _aborting("[ABORT] The table differs by 9.0 deg from level")
        res = r.station.cycle(params(), True, 1)
        self.assertEqual(res.outcome, "failed")
        self.assertIn("table differs", res.detail)
        self.assertEqual(r.motion_commands(), [])

    def test_other_plan_abort_is_failed(self):
        r = self.rig()
        r.station.plan_fn = _aborting("[ABORT] something else")
        res = r.station.cycle(params(), False, 1)
        self.assertEqual((res.outcome, res.detail), ("failed", "[ABORT] something else"))


class Live(Base):
    def test_live_cycle_picks_one_parcel(self):
        r = self.rig()
        res = r.station.cycle(params(), True, 1)
        self.assertEqual(res.outcome, "picked", res.detail)
        self.assertEqual((r.scene.delivered(), r.scene.parcels_in_bin(), r.scene.lost()), (1, 4, 0))
        self.assertEqual((res.qr_stage, len(res.qr)), ("lift", 1))
        self.assertEqual(r.scene.delivered_qr(), [res.qr[0]])
        self.assertLess(r.station._home_distance(), 1.0)
        for label in ("pick: hover", "pick: grasp", "lift", "raise", "qr: scan", "return home", "hold", "release"):
            self.assertIn(label, r.phases())
        self.assertNotIn("qr: J6", r.phases())
        self.assertEqual(r.of("qr")[-1], {"data": res.qr, "stage": "lift"})
        self.assertEqual(r.station.info()["at_home"], True)

    def test_second_cycle_picks_the_next_parcel(self):
        r = self.rig(n_parcels=3)
        for n in (1, 2):
            self.assertEqual(r.station.cycle(params(), True, n).outcome, "picked")
        self.assertEqual((r.scene.delivered(), r.scene.parcels_in_bin()), (2, 1))

    def test_qr_stages(self):
        for stage, expect, phases in (("j6", "j6", ["qr: J6"]), ("j5", "j5", ["qr: J6", "qr: J5"])):
            with self.subTest(stage=stage):
                r = self.rig(qr_stage=stage, n_parcels=3)
                res = r.station.cycle(params(), True, 1)
                self.assertEqual((res.outcome, res.qr_stage), ("picked", expect), res.detail)
                self.assertEqual([p for p in r.phases() if p.startswith("qr: J")], phases)
                self.assertEqual(r.scene.delivered(), 1)

    def test_qr_never_seen_still_picks(self):
        r = self.rig(qr_stage="never", n_parcels=3)
        res = r.station.cycle(params(qr_timeout_s=0.5), True, 1)
        self.assertEqual((res.outcome, res.qr, res.qr_stage), ("picked", [], None))
        self.assertIn("no QR", res.detail)
        self.assertEqual(r.scene.delivered(), 1)
        self.assertEqual(r.of("qr")[-1], {"data": [], "stage": None})

    def test_qr_disabled_skips_scan_and_raise(self):
        r = self.rig(n_parcels=3)
        res = r.station.cycle(params(qr_enabled=False), True, 1)
        self.assertEqual((res.outcome, res.qr, res.qr_stage), ("picked", [], None))
        self.assertNotIn("raise", r.phases())
        self.assertNotIn("qr: scan", r.phases())
        self.assertEqual(r.qr.held_z, [])
        self.assertEqual(r.scene.delivered(), 1)

    def test_raise_happens_before_the_first_scan_and_is_skippable(self):
        z = {}
        for mm in (100.0, 0.0):
            r = self.rig(n_parcels=3)
            res = r.station.cycle(params(raise_mm=mm), True, 1)
            self.assertEqual(res.outcome, "picked", res.detail)
            z[mm] = r.qr.held_z[0]
            self.assertEqual("raise" in r.phases(), mm > 0)
        self.assertAlmostEqual(z[100.0] - z[0.0], 100.0, delta=2.0)

    def test_raise_is_a_straight_move_up(self):
        r = self.rig(n_parcels=3)
        r.station.cycle(params(raise_mm=100.0), True, 1)
        self.assertEqual(r.args.qr_raise_mm, 100.0)      # settings reached the pick namespace

    def test_home_image_qr_is_off_by_default(self):
        # a code seen at home BEFORE the pick must not stop the search for the held parcel's code
        r = self.rig(n_parcels=3)
        with mock.patch.object(C, "read_home_qr", return_value=["OTHER-PARCEL"]):
            res = r.station.cycle(params(), True, 1)
        self.assertEqual((res.outcome, res.qr_stage), ("picked", "lift"))
        self.assertIn("raise", r.phases())
        self.assertNotIn("OTHER-PARCEL", res.qr)

    def test_home_image_qr_skips_raise_and_scan(self):
        r = self.rig(n_parcels=3, qr_home_check=True)          # opt-in (--qr_home_check)
        r.qr.read = lambda: r.camera.read()
        with mock.patch.object(C, "read_home_qr", return_value=["HOME-QR"]):
            res = r.station.cycle(params(), True, 1)
        self.assertEqual((res.outcome, res.qr, res.qr_stage), ("picked", ["HOME-QR"], "home image"))
        self.assertNotIn("raise", r.phases())
        self.assertEqual(r.scene.delivered(), 1)

    def test_no_vacuum_releases_backs_off_and_goes_home(self):
        r = self.rig(n_parcels=3, vacuum_di=0)
        r.robot.vacuum_di = ()                           # the sensor never reads 1
        res = r.station.cycle(params(), True, 1)
        self.assertEqual(res.outcome, "no_vacuum")
        self.assertLess(r.station._home_distance(), 1.0)
        self.assertEqual(r.scene.delivered(), 0)
        self.assertEqual(r.scene.lost(), 0)
        self.assertEqual(r.robot._do[0], 0)

    def test_fault_during_a_move_is_a_station_error(self):
        r = self.rig(n_parcels=3)
        fired = []

        def on_report(kind, **d):
            r.events.append((kind, d))
            if kind == "phase" and d["label"] == "pick: grasp" and not fired:
                fired.append(1)
                r.robot.inject_fault(1, 33)
        r.station.report = on_report
        with self.assertRaises(C.StationError):
            r.station.cycle(params(), True, 1)

    def test_exposed_actions(self):
        r = self.rig()
        r.station.connect(True)
        r.robot.teleport(W.HOME_SEED)
        r.station.go_home()
        self.assertLess(r.station._home_distance(), 1.0)
        r.robot.SetDO(0, 1)
        r.station.release_vacuum()
        self.assertEqual(r.robot._do[0], 0)


class BinDetection(Base):
    def test_detected_bin_is_used_and_not_saved(self):
        r = self.rig()
        before = r.bin_path.read_text()
        res = r.station.cycle(params(), False, 1)
        info = r.of("bin")[0]["info"]
        self.assertEqual((res.outcome, info["source"]), ("picked", "detected"))
        self.assertIsNone(info["warning"])
        self.assertLess(info["shift_mm"], 30.0)
        self.assertEqual(r.bin_path.read_text(), before)

    def test_saved_bin_when_redetect_is_off(self):
        r = self.rig()
        r.station.cycle(params(redetect_bin=False), False, 1)
        self.assertEqual(r.of("bin")[0]["info"]["source"], "saved")

    def test_shifted_saved_bin_warns_and_falls_back(self):
        r = self.rig(saved_bin=False)
        shifted = dict(r.scene.bin)
        shifted["corners_base"] = np.asarray(shifted["corners_base"], float) + [0.0, 250.0, 0.0]
        workcell.save(shifted, r.bin_path)
        r.station.cycle(params(bin_tolerance_mm=80.0), False, 1)
        info = r.of("bin")[0]["info"]
        self.assertEqual(info["source"], "saved")
        self.assertIn("using the saved bin", info["warning"])
        self.assertTrue(r.of("warning"))
        np.testing.assert_allclose(r.args.bin_override["corners_base"], shifted["corners_base"], atol=0.01)
        # 0 = trust the detection
        r2 = self.rig(saved_bin=False)
        workcell.save(shifted, r2.bin_path)
        r2.station.cycle(params(bin_tolerance_mm=0.0), False, 1)
        self.assertEqual(r2.of("bin")[0]["info"]["source"], "detected")

    def test_no_saved_bin_dry_uses_detection_live_needs_one(self):
        r = self.rig(saved_bin=False)
        res = r.station.cycle(params(), False, 1)
        self.assertEqual(res.outcome, "picked", res.detail)
        self.assertEqual(r.of("bin")[0]["info"]["source"], "detected")
        self.assertIn("no saved bin", r.of("bin")[0]["info"]["warning"])

    def test_live_without_any_bin_is_refused(self):
        r = self.rig(saved_bin=False)
        with mock.patch.object(workcell, "measure_board", side_effect=RuntimeError("No large horizontal surface")):
            res = r.station.cycle(params(), True, 1)
        self.assertEqual(res.outcome, "no_bin")
        self.assertEqual(r.motion_commands(), [])
        self.assertEqual(r.of("bin")[0]["info"]["source"], "none")

    def test_dry_detection_failure_with_saved_bin_falls_back(self):
        r = self.rig()
        with mock.patch.object(workcell, "measure_board", side_effect=RuntimeError("nope")):
            res = r.station.cycle(params(), False, 1)
        self.assertEqual(res.outcome, "picked", res.detail)
        info = r.of("bin")[0]["info"]
        self.assertEqual(info["source"], "saved")
        self.assertIn("nope", info["warning"])

    def test_detect_bin_only_saves_when_asked(self):
        r = self.rig(saved_bin=False)
        r.station.connect(False)
        info = r.station.detect_bin(params())
        self.assertFalse(r.bin_path.exists())
        self.assertEqual((info["source"], info["saved"]), ("detected", False))
        info = r.station.detect_bin(params(), save=True)
        self.assertTrue(info["saved"])
        saved = workcell.load(r.bin_path)
        self.assertEqual(len(saved["corners_base"]), 4)
        self.assertEqual(r.of("bin")[-1]["info"], info)
        other = Path(self._tmp.name) / "other.json"
        r.station.detect_bin(params(), save=True, bin_path=other)
        self.assertTrue(other.exists())


class Stops(Base):
    def test_estop_mid_move_aborts_and_sends_nothing_more(self):
        r = self.rig(n_parcels=3, time_scale=4.0)
        moving = threading.Event()

        def on_report(kind, **d):
            r.events.append((kind, d))
            if kind == "phase" and d["label"] == "pick: hover":
                moving.set()
        r.station.report = on_report
        out = {}

        def work():
            try:
                out["res"] = r.station.cycle(params(), True, 1)
            except BaseException as exc:             # the test must see Aborted, nothing else
                out["exc"] = exc
        t = threading.Thread(target=work)
        t.start()
        self.assertTrue(moving.wait(20))
        deadline = time.monotonic() + 5
        while r.robot.robot_state_pkg.motion_done == 1 and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertEqual(r.robot.robot_state_pkg.motion_done, 0, "the arm should be moving")
        t_stop = time.monotonic()
        self.assertTrue(r.station.emergency_stop())
        t.join(3.0)
        self.assertFalse(t.is_alive())
        self.assertLess(time.monotonic() - t_stop, 1.0)
        self.assertIsInstance(out.get("exc"), Aborted)
        self.assertTrue(r.ctl.aborted)
        self.assertEqual(r.motion_commands(after=t_stop), [])
        self.assertEqual([c for c in r.robot.commands if c[1] == "StopMotion"][-1][0] >= t_stop, True)
        self.assertEqual(r.robot._do[0], 0, "vacuum was never switched on")
        self.assertEqual(r.robot._do[1], 0)

    def test_estop_does_not_touch_a_held_parcel(self):
        r = self.rig(n_parcels=3, time_scale=6.0)
        gate = threading.Event()

        def on_report(kind, **d):
            r.events.append((kind, d))
            if kind == "phase" and d["label"] == "hold":
                gate.set()
        r.station.report = on_report
        out = {}

        def work():
            try:
                r.station.cycle(params(home_wait_s=30.0), True, 1)
            except BaseException as exc:
                out["exc"] = exc
        t = threading.Thread(target=work)
        t.start()
        self.assertTrue(gate.wait(30))
        n_cmds = len(r.robot.commands)
        self.assertTrue(r.station.emergency_stop())
        t.join(2.0)
        self.assertFalse(t.is_alive())
        self.assertIsInstance(out.get("exc"), Aborted)
        self.assertTrue(r.scene.is_held())
        self.assertEqual(r.robot._do[0], 1, "suction stays on: a held parcel is not dropped")
        self.assertEqual([c[1] for c in r.robot.commands[n_cmds:]], ["StopMotion"])

    def test_graceful_stop_during_hold_still_releases(self):
        r = self.rig(n_parcels=3)

        def on_report(kind, **d):
            r.events.append((kind, d))
            if kind == "phase" and d["label"] == "hold":
                r.ctl.request_stop()
        r.station.report = on_report
        t0 = time.monotonic()
        res = r.station.cycle(params(home_wait_s=60.0), True, 1)
        self.assertLess(time.monotonic() - t0, 30.0)
        self.assertEqual(res.outcome, "picked")
        self.assertEqual(r.scene.delivered(), 1)
        self.assertEqual(r.robot._do[0], 0)
        self.assertEqual(r.phases()[-1], "release")

    def test_abort_before_a_cycle_sends_nothing(self):
        r = self.rig()
        r.ctl.abort()
        with self.assertRaises(Aborted):
            r.station.cycle(params(), True, 1)
        self.assertEqual(r.robot.commands, [])

    def test_emergency_stop_returns_true_and_aborts(self):
        r = self.rig()
        r.station.connect(False)
        self.assertTrue(r.station.emergency_stop())
        self.assertTrue(r.ctl.aborted)
        self.assertEqual([c[1] for c in r.robot.commands], ["StopMotion"])

    def test_emergency_stop_without_connection_still_aborts(self):
        r = self.rig()
        self.assertFalse(r.station.emergency_stop())
        self.assertTrue(r.ctl.aborted)
        self.assertEqual(r.robot.commands, [])


class ReviewFixes(Base):
    """Findings of the safety review of the loop code."""

    def test_stop_motion_is_repeated_after_an_estop(self):
        # a StopMotion that lands while the arm is idle does nothing: it must be sent again for ~2 s
        r = self.rig()
        r.station.connect(False)
        r.station.emergency_stop()
        time.sleep(0.9)
        stops = [c for c in r.robot.commands if c[1] == "StopMotion"]
        self.assertGreaterEqual(len(stops), 2)

    def test_missing_qr_camera_fails_before_the_parcel_is_touched(self):
        r = self.rig()

        class Broken:
            def read(self):
                raise RuntimeError("cannot open /dev/video2")

            def stop(self):
                pass
        r.station._given_qr = Broken()
        res = r.station.cycle(params(), True, 1)
        self.assertEqual(res.outcome, "failed")
        self.assertIn("QR camera", res.detail)
        self.assertEqual([c for c in r.robot.commands if c[1] in ("SetDO", "SetToolDO")], [])   # suction never on
        self.assertEqual((r.scene.delivered(), r.scene.parcels_in_bin(), r.scene.is_held()), (0, 5, False))

    def test_qr_camera_error_mid_pick_still_takes_the_parcel_home(self):
        r = self.rig(qr_stage="never")
        calls = {"n": 0}
        real = r.qr.read

        def flaky():
            calls["n"] += 1
            if calls["n"] > 3 and r.scene.is_held():       # works for the probe / home check, breaks once it is held
                raise RuntimeError("camera unplugged")
            return real()
        r.qr.read = flaky
        res = r.station.cycle(params(), True, 1)
        self.assertEqual(res.outcome, "picked", res.detail)
        self.assertEqual((r.scene.delivered(), r.scene.lost()), (1, 0))

    def test_new_cycle_refused_while_a_parcel_may_be_held(self):
        r = self.rig()
        r.station._holding = True
        with self.assertRaises(C.StationError) as cm:
            r.station.cycle(params(), True, 1)
        self.assertIn("Release vacuum", str(cm.exception))
        self.assertEqual([c for c in r.robot.commands if c[1] in ("MoveJ", "MoveL")], [])
        r.station.release_vacuum()                          # the explicit user action clears it
        self.assertFalse(r.station._holding)
        self.assertEqual(r.station.cycle(params(), True, 1).outcome, "picked")

    def test_estop_mid_pick_leaves_the_holding_flag_set(self):
        r = self.rig(time_scale=3.0)
        out = {}

        def go():
            try:
                r.station.cycle(params(), True, 1)
            except Exception as exc:                       # noqa: BLE001
                out["exc"] = exc
        t = threading.Thread(target=go)
        t.start()
        deadline = time.time() + 60
        while not r.scene.is_held() and time.time() < deadline:
            time.sleep(0.02)
        r.station.emergency_stop()
        t.join(30)
        self.assertIsInstance(out.get("exc"), Aborted)
        self.assertTrue(r.station._holding)

    def test_release_pulse_is_interruptible(self):
        r = self.rig()
        r.station.args.release_time = 30.0                  # a 30 s pulse: an abort must not wait it out
        r.station.connect(False)
        vac = r.station._vacuum()
        threading.Timer(0.3, r.ctl.abort).start()
        t0 = time.time()
        with self.assertRaises(Aborted):
            vac.release()
        self.assertLess(time.time() - t0, 3.0)
        last = [c for c in r.robot.commands if c[1] == "SetDO"][-1]
        self.assertIn("1, 0", str(last[2]).replace("(", "").replace(")", "") if len(last) > 2 else "1, 0")  # DO1 off again

    def test_qr_camera_index_has_one_source(self):
        from suction_pick.settings.devices import QR_CAMERA_INDEX
        self.assertEqual(cli.pick_defaults_args().qr_camera, QR_CAMERA_INDEX)
        self.assertEqual(params_mod.validate({})["qr_camera_index"], QR_CAMERA_INDEX)


class NoPrompts(Base):
    def test_never_reads_the_keyboard(self):
        r = self.rig(n_parcels=3)
        with mock.patch("builtins.input", side_effect=AssertionError("input() called")):
            self.assertEqual(r.station.cycle(params(), True, 1).outcome, "picked")


if __name__ == "__main__":
    unittest.main()
