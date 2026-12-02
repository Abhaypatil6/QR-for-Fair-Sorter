"""PickStation: ONE persistent robot + camera session that runs full pick cycles (the continuous loop).

A cycle = home -> ONE capture (bin detection + planning) -> pick -> lift -> raise -> QR check -> home ->
hold -> release. It reuses the helpers of robot/pick.py and robot/pick_qr.py and differs from the one-shot
`run()` / `run_qr()` in what a loop needs:

  * nothing ever asks on the keyboard (no input()): a controller fault is REFUSED (StationError), never
    reset by itself; the user resets it explicitly (reset_fault());
  * every robot / vacuum command goes through `ctl.check()` first, so an emergency stop (RunControl.abort)
    means no further command is sent. Aborted propagates and the vacuum is LEFT AS IT IS: switching it off
    would drop a held parcel;
  * a graceful stop (ctl.request_stop) only shortens the hold at home: the parcel is still released;
  * the bin is measured again from the same capture as the planning and checked against the saved bin;
    the choice goes into `args.bin_override` and is never written to bin.json (detect_bin(save=True) does).
"""

from __future__ import annotations

import threading
import time
import xmlrpc.client
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from cube_pick.config import ROBOT_IP, TOOL_COORDS, connect_robot, ensure_automatic
from cube_pick.robot.home_pos import HOME_POSE, home_joints
from cube_pick.robot.pick_cube import CAM_RPY_DEFAULT, VEL_LIFT, VEL_TRAVEL, Cell, call

from suction_pick.app import params as params_mod
from suction_pick.robot import workcell
from suction_pick.robot.control import Aborted, RunControl
from suction_pick.robot.fence import FenceStop, stop_motion
from suction_pick.vision.qr_view import PlanningView, QRView
from suction_pick.robot.pick import (Motor, Vacuum, descend_with_suction, scaled_vel, make_arm_walls, make_fence, make_movers, measure_and_plan,
                                     choose_route)
from suction_pick.robot.pick_qr import _raise_problem
from suction_pick.robot.pick_qr import (J5_LIMIT, J6_LIMIT, adaptive_plan, drop_joints, drop_problem, go_to_drop_pose, extra_j5, j6_more_deg, make_qr_camera, move_joint,
                                        turn_j6_more,
                                        qr_sequence, raise_for_scan, go_to_pretilt_pose, go_to_scan_pose, scan_pose_problem)
from suction_pick.settings.paths import OUTPUT_DIR
from suction_pick.vision.camera import CameraSession
from suction_pick.vision.geometry import depth_to_points
from suction_pick.vision.qr import QRWatcher

HOME_TOL_MM = 1.0           # closer than this to HOME_POSE = "at home" (no move needed)
BIN_SIZE_TOL = 0.15         # detected bin sides may differ this much (fraction) from the saved ones
BIN_NORMAL_TOL_DEG = 5.0
BIN_Z_TOL_MM = 40.0
_ROBOT_ERRORS = (RuntimeError, TimeoutError, OSError, xmlrpc.client.Error)
_DETECT_ERRORS = (RuntimeError, ValueError, cv2.error, np.linalg.LinAlgError)


@dataclass
class CycleResult:
    outcome: str            # "picked" | "empty" | "no_route" | "no_vacuum" | "no_bin" | "failed"
    detail: str = ""
    qr: list = field(default_factory=list)
    qr_stage: str | None = None      # "home image" | "lift" | "j6" | "j5" | None
    seconds: float = 0.0
    grasp: dict | None = None        # {"tcp_mm": [x, y, z], "tilt_deg": float, "n_objects": int}
    overlay: str | None = None       # overlay.png of this cycle's plan

    def as_dict(self) -> dict:
        return asdict(self)


class StationError(RuntimeError):
    """Unrecoverable for the loop (controller fault, lost connection, tool mismatch, virtual wall hit...)."""


class _NoBin(Exception):
    """Live cycle without any bin: refuse before planning (internal, turned into outcome 'no_bin')."""


# ── bin checks (pure functions, tested without a robot) ─────────────────────────────────────────
def _centre(bin_) -> np.ndarray:
    return np.asarray(bin_["corners_base"], float).mean(axis=0)


def check_bin(detected: dict, saved: dict, tol_mm: float) -> tuple[float, list[str]]:
    """(centre shift mm, problems) of a freshly detected bin against the saved one. No problems = plausible.
    tol_mm = 0 means 'trust the detection': the shift is reported but nothing is rejected."""
    shift = float(np.linalg.norm(_centre(detected) - _centre(saved)))
    if tol_mm <= 0:
        return shift, []
    problems = []
    if shift > tol_mm:
        problems.append(f"centre moved {shift:.0f} mm (limit {tol_mm:g})")
    for a, b in zip(sorted(detected["size_mm"], reverse=True), sorted(saved["size_mm"], reverse=True)):
        if b > 0 and abs(a - b) / b > BIN_SIZE_TOL:
            problems.append(f"size {a:.0f} mm vs saved {b:.0f} mm (limit {BIN_SIZE_TOL:.0%})")
            break
    nd = np.asarray(detected["normal_base"], float)
    ns = np.asarray(saved["normal_base"], float)
    tilt = float(np.degrees(np.arccos(np.clip(nd @ ns / np.linalg.norm(nd) / np.linalg.norm(ns), -1.0, 1.0))))
    if tilt > BIN_NORMAL_TOL_DEG:
        problems.append(f"normal differs {tilt:.1f} deg (limit {BIN_NORMAL_TOL_DEG:g})")
    dz = abs(float(_centre(detected)[2] - _centre(saved)[2]))
    if dz > BIN_Z_TOL_MM:
        problems.append(f"height differs {dz:.0f} mm (limit {BIN_Z_TOL_MM:g})")
    return shift, problems


def bin_info(bin_, source: str, shift=None, warning=None) -> dict:
    """The dict report('bin', info=...) and the status page show."""
    if bin_ is None:
        return {"source": "none", "size_mm": None, "z_mm": None, "date": None, "shift_mm": None,
                "warning": warning}
    return {"source": source, "size_mm": [int(round(float(v))) for v in bin_["size_mm"]],
            "z_mm": round(float(_centre(bin_)[2]), 1), "date": str(bin_.get("date", "?")),
            "shift_mm": None if shift is None else round(float(shift), 1), "warning": warning}


def _as_bin(board: dict, saved: dict | None) -> dict:
    """A measure_board() result shaped like workcell.load()'s (what workcell.for_args hands out)."""
    floor = board.get("floor_z")
    if floor is None and saved is not None:
        floor = saved.get("floor_z")        # the floor does not move; the camera often cannot see it
    return {"corners_base": np.asarray(board["corners_base"], float),
            "normal_base": np.asarray(board["normal_base"], float), "size_mm": [float(v) for v in board["size_mm"]],
            "date": datetime.now().isoformat(timespec="seconds"), "cut_sides": list(board.get("cut_sides", [])),
            "floor_z": floor}


def _prune_qr_folders(root=None) -> None:
    """Keep only the newest KEEP_QR_RUNS (5) qr_<stamp> folders; never breaks a cycle."""
    try:
        from suction_pick.app.cli import KEEP_QR_RUNS, prune_outputs
        prune_outputs(keep=10 ** 9, keep_qr=KEEP_QR_RUNS, root=root)   # run folders are pruned by the plan itself
    except Exception as exc:                                     # noqa: BLE001
        print(f"[OUT] could not remove old QR folders: {exc}")


def _is_twin(robot) -> bool:
    return hasattr(robot, "stop_motion") and hasattr(robot, "scene")


# ── the station ──────────────────────────────────────────────────────────────────────────────────
class PickStation:
    def __init__(self, args, plan_fn, *, ctl: RunControl, robot=None, camera=None, qr_camera=None,
                 report=lambda kind, **data: None, say=print, bin_path=None):
        """args: the `pick` namespace (cli.pick_defaults_args). robot / camera / qr_camera: fakes (the twin) or
        None = the real robot, the Orbbec and the QR webcam args.qr_camera, opened lazily. The Orbbec is used
        for depth / planning ONLY; QR codes are read from the QR camera only. bin_path: where the saved bin
        is read from (default data/bin.json; tests pass a tmp file)."""
        if args.release_do >= 0 and args.release_do in args.vacuum_do:
            raise ValueError(f"DO{args.release_do} is both the suction output and the release output")
        self.args, self.plan_fn, self.ctl, self.report, self.say = args, plan_fn, ctl, report, say
        self.bin_path = Path(bin_path) if bin_path is not None else workcell.BIN_FILE
        self.save_qr_images = True
        self._given_robot, self._given_camera, self._given_qr = robot, camera, qr_camera
        self._robot = self._cell = self._q_home = self._camera = self._qr_cam = None
        self._qr_owned = False
        self.last_bin: dict | None = None
        self._box_plan: list | None = None    # boxes numbered at the first scan: [{"n", "xyz", "done"}]
        self._holding = False        # suction was switched on and not yet released: a parcel may be held
        self._queue: list = []       # boxes of the last scan still to pick WITHOUT a new scan: [{"n", "grasps"}]
        self._queue_overlay = None   # the image of that scan (shown again for the queued picks)

    # ── small helpers ──────────────────────────────────────────────────────────────────────────
    def _phase(self, label: str) -> None:
        self.report("phase", label=label)
        self.say(f"[PHASE] {label}")

    def _need_robot(self, cell: bool = True):
        if self._robot is None or (cell and self._cell is None):
            raise StationError("not connected: connect first")
        return self._robot

    def _flange(self):
        return list(self._robot.robot_state_pkg.flange_cur_pos)

    def _home_distance(self) -> float:
        return float(np.linalg.norm(np.subtract(self._flange()[:3], HOME_POSE[:3])))

    def _known_bin(self):
        """The bin in force: the loop's own choice, else the saved one (None = no bin at all)."""
        override = getattr(self.args, "bin_override", None)
        return override if override is not None else workcell.load(self.bin_path)

    def _fence(self):
        """Live wall monitor for the bin in force (None without a bin). The twin gets its own stop function."""
        args = self.args
        if args.no_bin:
            return None
        bin_ = self._known_bin()
        if bin_ is None:
            return None
        args.bin_override = bin_
        fence = make_fence(self._robot, self._cell, args)
        if fence is not None and _is_twin(self._robot):
            fence.stop_fn = self._robot.stop_motion
        return fence

    def _movers(self):
        """(watch, mv, home) with ctl.check() in front of every move."""
        watch, raw_mv, raw_home = make_movers(self._cell, self._robot, self._fence(), self.args)

        def mv(kind, pose, vel, label, settle=0.0):
            self.ctl.check()
            raw_mv(kind, pose, vel, label, settle=settle)

        def home(label, settle=0.0):
            self.ctl.check()
            raw_home(label, settle=settle)
        return watch, mv, home

    def _vacuum(self) -> Vacuum:
        a = self.args
        return Vacuum(self._robot, a.vacuum_do, a.tool_io, len(a.vacuum_do),
                      None if a.release_do < 0 else a.release_do, a.release_time,
                      sleep=lambda s: self.ctl.sleep(s, stop_ends=False),
                      keep_on=bool(getattr(a, "keep_suction", False)),
                      release_delay=getattr(a, "release_delay", 0.3))

    # ── lifecycle ──────────────────────────────────────────────────────────────────────────────
    def connect(self, live: bool) -> None:
        """Idempotent. Refuses an active controller fault (no auto-reset). live: also automatic mode."""
        args = self.args
        try:
            if self._robot is None:
                robot = self._given_robot if self._given_robot is not None else connect_robot()
                self._robot = robot
            robot = self._robot
            st = robot.robot_state_pkg
            if st.main_code or st.sub_code or getattr(st, "EmergencyStop", 0):
                raise StationError(f"controller fault active: main {st.main_code} / sub {st.sub_code}"
                                   f"{' (E-stop pressed)' if getattr(st, 'EmergencyStop', 0) else ''}. "
                                   "Clear it on the pendant, or use 'reset fault' once it is safe.")
            self.ctl.check()                     # an emergency stop during connect: send nothing more
            if live and st.robot_mode != 0:
                if _is_twin(robot):
                    robot.Mode(0)
                else:
                    ensure_automatic(robot)     # SDK motion needs automatic mode
            self.ctl.check()
            if self._cell is None:
                from suction_pick.robot.calibrate import load_cam_calib
                cam_rpy, cam_xyz, source = load_cam_calib(CAM_RPY_DEFAULT, TOOL_COORDS[args.cam_tool][:3])
                self.say(f"[CAM] camera calibration from {source}")
                self._cell = Cell(robot, args.cam_tool, args.suction_tool, args.cam_yaw,
                                  None if args.use_tool_rotation else cam_rpy, cam_xyz=cam_xyz)
                self._q_home = [float(v) for v in home_joints(robot)]   # raises if HOME has no IK solution
            self._open_cameras()
        except StationError:
            raise
        except _ROBOT_ERRORS as exc:
            raise StationError(str(exc)) from exc

    def _open_cameras(self) -> None:
        if self._camera is None:
            raw = self._given_camera
            session = raw if isinstance(raw, CameraSession) else CameraSession(camera=raw)
            self._camera = PlanningView(session, owns=True).start()      # live view for the web page
        from suction_pick.settings.devices import QR_CAMERA_INDEX
        wanted = int(getattr(self.args, "qr_camera", QR_CAMERA_INDEX))
        if self._given_qr is not None:
            if self._qr_cam is None:
                self._qr_cam, self._qr_owned = QRView(self._given_qr, owns=False).start(), False
        elif self._qr_cam is None or self._qr_cam.index != wanted:
            if self._qr_cam is not None:
                self._qr_cam.close()
            # lazy: the webcam opens on the first read (by the live preview or the scanner)
            self._qr_cam, self._qr_owned = QRView(make_qr_camera(self.args), owns=True).start(), True

    def close(self) -> None:
        """Close the cameras this station opened (a handed-in QR camera is the caller's) and forget the robot."""
        for cam in (self._camera, self._qr_cam):        # QRView.close() only closes a camera it owns
            if cam is not None:
                try:
                    cam.close()
                except Exception as exc:   # closing must not mask the reason we are closing
                    self.say(f"[STATION] camera close failed: {exc}")
        robot, self._robot, self._cell, self._camera, self._qr_cam = self._robot, None, None, None, None
        if robot is not None and robot is not self._given_robot and hasattr(robot, "CloseRPC"):
            try:
                robot.CloseRPC()
            except Exception:
                pass

    def cam_view_jpeg(self):
        """(JPEG bytes, version) of the live planning-camera view, or None. Any thread (cached frame only)."""
        view = self._camera
        return view.jpeg() if isinstance(view, PlanningView) else None

    def qr_view_jpeg(self):
        """(JPEG bytes, version) of the live QR camera view, or None. Reads only the cached frame: any thread."""
        view = self._qr_cam
        return view.jpeg() if isinstance(view, QRView) else None

    def info(self) -> dict:
        """Status for the page. Reads ONLY robot_state_pkg (no RPC), so any thread may call it."""
        robot = self._robot
        if robot is None:
            return {"connected": False, "ip": ROBOT_IP, "mode": "unknown", "fault": None, "joints_deg": None,
                    "flange_mm": None, "at_home": None}
        st = robot.robot_state_pkg
        flange, joints = list(st.flange_cur_pos), list(st.jt_cur_pos)
        main, sub = int(st.main_code), int(st.sub_code)
        return {"connected": True, "ip": "twin (simulated)" if _is_twin(robot) else ROBOT_IP,
                "mode": {0: "automatic", 1: "manual"}.get(int(st.robot_mode), "unknown"),
                "fault": [main, sub] if (main or sub) else None,
                "joints_deg": [round(float(v), 2) for v in joints],
                "flange_mm": [round(float(v), 2) for v in flange],
                "at_home": bool(np.linalg.norm(np.subtract(flange[:3], HOME_POSE[:3])) < HOME_TOL_MM)}

    def emergency_stop(self) -> bool:
        """Any thread. ctl.abort() FIRST (the worker sends nothing more), then StopMotion over a fresh
        connection (it must work while the worker is blocked inside a move). False if not connected."""
        self.ctl.abort()
        robot = self._robot
        if robot is None:
            return False
        send = (lambda: bool(robot.stop_motion())) if _is_twin(robot) else (lambda: stop_motion(ROBOT_IP))
        try:
            ok = send()
        except Exception as exc:
            self.say(f"[STOP] StopMotion failed: {exc} - PRESS THE E-STOP")
            return False

        def repeat():
            # The worker may have passed its last ctl.check() and be about to send a MoveL: a StopMotion that
            # arrived while the arm was still idle does nothing. Send it again for ~2 s (harmless when idle).
            for wait in (0.25, 0.5, 0.75, 0.5):
                time.sleep(wait)
                if not self.ctl.aborted:          # a new run was started meanwhile: do not stop it
                    return
                try:
                    send()
                except Exception:
                    pass
        threading.Thread(target=repeat, name="stop-repeat", daemon=True).start()
        return ok

    def reset_fault(self) -> None:
        """Explicit user action: ResetAllError and wait until the controller reports no fault."""
        robot = self._need_robot(cell=False)     # works after a connect() that refused the fault
        self.ctl.check()
        try:
            call("ResetAllError", robot.ResetAllError())
            st = robot.robot_state_pkg
            deadline = time.monotonic() + 3.0
            while (st.main_code or st.sub_code) and time.monotonic() < deadline:
                time.sleep(0.1)
        except _ROBOT_ERRORS as exc:
            raise StationError(str(exc)) from exc
        if st.main_code or st.sub_code:
            raise StationError(f"fault {st.main_code}/{st.sub_code} is still active after ResetAllError; "
                               "check the pendant")
        self.say("[ROBOT] fault reset")

    def _motor(self) -> Motor:
        return Motor(self._robot, getattr(self.args, "motor_do", -1), self.args.tool_io)

    def suction_off(self) -> None:
        """End of a run: switch the always-on suction output off (nothing is held at that point)."""
        if self._robot is None or self._holding:
            return
        self._vacuum().force_off()
        self._motor().off()

    def release_vacuum(self) -> None:
        """Suction OFF + release pulse (a held parcel drops: only on the user's explicit request)."""
        self._need_robot(cell=False)
        self.ctl.check()
        try:
            self._vacuum().release()
            self._holding = False
        except _ROBOT_ERRORS as exc:
            raise StationError(str(exc)) from exc

    def go_home(self) -> None:
        """Joint move to HOME_POSE, watched by the virtual-wall fence when a bin is known. No prompt."""
        self._need_robot()
        try:
            self._phase("home")
            _, mv, home = self._movers()
            self._lift_clear_of_walls(mv)       # from low in the bin: straight up first, never swing through a wall
            home("home")
        except FenceStop as exc:
            raise StationError(f"virtual wall: {exc}") from exc
        except _ROBOT_ERRORS as exc:
            raise StationError(str(exc)) from exc

    def _lift_clear_of_walls(self, mv) -> None:
        """The arm is low (e.g. stopped mid-pick): a joint move home swings the wrist / camera sideways and can hit
        a (virtual) wall. Go straight up first until the tool is via_clearance above the wall tops (or as high
        as the arm reaches), keeping x, y and the orientation."""
        if self._home_distance() <= HOME_TOL_MM or self.args.no_bin:
            return
        bin_ = self._known_bin()
        if bin_ is None:
            return
        wall_top = float(np.max(np.asarray(bin_["corners_base"])[:, 2])) + float(self.args.bin_height)
        pose = list(self._cell.gripper_pose())
        need = wall_top + float(self.args.via_clearance) - pose[2]
        if need <= 5:
            return
        q_now = [float(v) for v in call("GetActualJointPosDegree", self._robot.GetActualJointPosDegree())]
        for frac in (1.0, 0.75, 0.5, 0.25):
            target = list(pose)
            target[2] += need * frac
            if _raise_problem(self._cell, target, q_now) is None:
                self.say(f"[HOME] tool is {need:.0f} mm below a safe height above the walls: going straight up "
                         f"{need * frac:.0f} mm first")
                mv("lin", target, VEL_LIFT, "straight up before home")
                return
        self.say("[HOME] cannot go straight up from here: joint move home directly")

    # ── bin ────────────────────────────────────────────────────────────────────────────────────
    def detect_bin(self, params: dict, save: bool = False, bin_path=None) -> dict:
        """Capture where the arm is (normally home), measure the board, compare with the saved bin.
        Returns the bin info dict (+ "valid", "saved"). save=True writes it (workcell.save) to `bin_path`
        (default: this station's bin file = data/bin.json): only when asked. RuntimeError if no board is found."""
        params = params_mod.validate(params)
        self._need_robot()
        self.ctl.check()
        try:
            self._phase("scan")
            cell = self._cell
            cell.wait_still()
            T_base_cam = cell.flange() @ cell.T_flange_optical
            _, depth, K = self._camera.capture(self.args.frames)
        except _ROBOT_ERRORS as exc:
            raise StationError(str(exc)) from exc
        saved = workcell.load(self.bin_path)
        try:
            board = workcell.measure_board(depth_to_points(depth, K), K, T_base_cam)
        except _DETECT_ERRORS as exc:
            raise RuntimeError(f"bin detection failed: {exc}") from exc
        found = _as_bin(board, saved)
        shift, problems = (None, []) if saved is None else check_bin(found, saved, params["bin_tolerance_mm"])
        warning = ("differs from the saved bin: " + "; ".join(problems)) if problems else None
        if warning:
            self.report("warning", text=warning)
        info = {**bin_info(found, "detected", shift, warning), "valid": not problems, "saved": False}
        if save:
            workcell.save({**board, "floor_z": found["floor_z"]}, bin_path if bin_path is not None else self.bin_path)
            info["saved"] = True
            self.say(f"[BIN] saved to {bin_path if bin_path is not None else self.bin_path}")
        self.report("bin", info=info)
        return info

    def _choose_bin(self, params, depth, K, T_base_cam, saved):
        """(bin or None, info): detection checked against the saved bin; the saved bin is the fallback."""
        warning = detected = None
        if self.args.no_bin:
            return None, bin_info(None, "none", None, "--no_bin: no virtual walls")
        if params["redetect_bin"]:
            try:
                detected = _as_bin(workcell.measure_board(depth_to_points(depth, K), K, T_base_cam), saved)
            except _DETECT_ERRORS as exc:
                warning = f"bin detection failed ({exc}): " + ("using the saved bin" if saved else "no saved bin")
        shift = None
        if detected is not None and saved is not None:
            shift, problems = check_bin(detected, saved, params["bin_tolerance_mm"])
            if problems:
                warning = "detected bin rejected (" + "; ".join(problems) + "): using the saved bin"
                detected = None
        elif detected is not None:
            warning = "no saved bin: using the detection unchecked (python run.py bin saves one)"
        if detected is not None:
            return detected, bin_info(detected, "detected", shift, warning)
        return saved, bin_info(saved, "saved" if saved is not None else "none", shift, warning)

    # ── one cycle ──────────────────────────────────────────────────────────────────────────────
    def cycle(self, params: dict, live: bool, n: int) -> CycleResult:
        t0 = time.monotonic()
        params = params_mod.validate(params)
        args = self.args
        params_mod.apply_to_args(args, params)
        args.execute = bool(live)             # plan_fn aborts on a mis-calibrated table only when live
        no_bin0 = args.no_bin
        try:
            res = self._cycle(params, live, n)
        except (StationError, Aborted):
            self._queue = []                   # after a stop / error the bin is scanned again
            raise
        except FenceStop as exc:
            self._queue = []
            raise StationError(f"virtual wall: {exc}") from exc
        except _ROBOT_ERRORS as exc:
            self._queue = []
            raise StationError(str(exc)) from exc
        finally:
            args.no_bin = no_bin0
        res.seconds = round(time.monotonic() - t0, 2)
        self.say(f"[CYCLE {n}] {res.outcome}: {res.detail} ({res.seconds:.1f} s)")
        return res

    def _cycle(self, params: dict, live: bool, n: int) -> CycleResult:
        args, ctl, say = self.args, self.ctl, self.say
        ctl.check()
        self.connect(live)
        if live and self._holding:
            raise StationError("the last cycle ended with the suction ON: a parcel may still be in the gripper. "
                               "Move it home and press 'Release vacuum' first (a new pick would drop it).")
        robot, cell = self._robot, self._cell
        overlay: list = [None]
        state = {"qr": [], "grasp": None, "exit": None}

        def result(outcome, detail="", qr=None, stage=None, grasp=None):
            return CycleResult(outcome, detail, list(qr or []), stage, 0.0, grasp or state["grasp"], overlay[0])

        # 1. home
        if live and self._home_distance() > HOME_TOL_MM:
            self.go_home()
        if not live:
            self._queue = []
        if self._queue:                          # boxes left from the last scan: pick the next one, no new scan
            queued = self._route_from_queue(args, say)
            if queued is not None:
                route, box, q_now, walls = queued
                overlay[0] = self._queue_overlay
                state["box"] = box
                say(f"[BATCH] picking BOX {box} from the last scan (no new scan; "
                    f"{len(self._queue)} more box(es) queued after this one)")
                return self._after_route(params, live, route, q_now, walls, state, result)
            say("[BATCH] no box left from the last scan has a safe route -> scanning the bin again")
        # 2-4. ONE capture: bin detection + QR at home + plan
        self._phase("scan")
        ctl.check()
        def guarded(*a):                       # remember a table-tilt abort: adaptive_plan would turn it into []
            try:
                return self.plan_fn(*a)
            except SystemExit as exc:
                state["exit"] = str(exc.code if exc.code is not None else exc)
                raise
        planner = adaptive_plan(guarded, args, state, say=say, restore=True)

        def plan_with_bin(bgr, depth, K, points, T_base_cam):
            self._phase("bin")
            saved = workcell.load(self.bin_path)
            chosen, info = self._choose_bin(params, depth, K, T_base_cam, saved)
            if info["warning"]:
                self.report("warning", text=info["warning"])
                say(f"[BIN] WARNING: {info['warning']}")
            self.last_bin = info
            self.report("bin", info=info)
            if chosen is None and live:
                raise _NoBin("no saved bin and the detection failed" if params["redetect_bin"]
                             else "no saved bin (run: python run.py bin)")
            args.bin_override = chosen
            args.no_bin = chosen is None            # dry run without any bin: plan without walls
            self._phase("plan")
            return planner(bgr, depth, K, points, T_base_cam)

        todo = [b for b in (self._box_plan or []) if not b["done"]]
        args.box_plan = todo or None               # keep the numbers of the first scan until all are picked
        args.last_boxes, args.last_boxes_fresh = [], False
        args.last_seen = 0
        try:
            grasps = measure_and_plan(cell, args, plan_with_bin, camera=self._camera)
        except _NoBin as exc:
            return result("no_bin", f"{exc}: the loop never runs live without the virtual walls")
        except SystemExit as exc:               # table-tilt abort of plan_fn (recoverable: user recalibrates)
            return result("failed", str(exc.code if exc.code is not None else exc))
        last = getattr(self.plan_fn, "last", None)
        last = last if isinstance(last, dict) else {}
        if last.get("overlay") is not None and Path(last["overlay"]).exists():
            overlay[0] = str(last["overlay"])
            self.report("image", path=overlay[0])
        if state["qr"]:
            self.report("qr", data=list(state["qr"]), stage="home image")
        if args.last_boxes and (args.last_boxes_fresh or self._box_plan is None):
            self._box_plan = [dict(b, done=False) for b in args.last_boxes]
            say(f"[BOXES] {len(self._box_plan)} box(es) numbered on this scan; they are picked in this order: "
                + ", ".join(f"BOX {b['n']}" for b in self._box_plan))
        if not grasps:
            self._box_plan = None                  # bin empty: the next scan numbers the boxes again
            if state["exit"]:
                return result("failed", state["exit"])
            if args.last_seen:
                return result("no_route", f"{args.last_seen} box(es) seen, but none has a safe grasp (see the "
                                          "[BOXES] lines above)")
            cut = (last.get("stats") or {}).get("cut_off_at_image_edge") or []
            if cut:
                return result("empty", f"No boxes detected in the bin - but {len(cut)} box(es) at the edge of the camera "
                                       "image are not fully in view and are not picked (move them, or the camera)")
            return result("empty", "No boxes detected in the bin")
        # 5. route
        ctl.check()
        q_now = [float(v) for v in call("GetActualJointPosDegree", robot.GetActualJointPosDegree())]
        walls = make_arm_walls(robot, args)
        route = choose_route(cell, grasps, args, q_now, self._q_home, walls, say)
        if route is None:
            return result("no_route", f"none of the {len(grasps)} grasp(s) has a safe reachable route")
        _, g, wps, _ = route
        region_n = {int(r): b["n"] for b in args.last_boxes for r in b.get("regions", [b["region"]])}

        def box_of(gr):
            return next((region_n[int(r)] for r, a in zip(gr.cup_labels, gr.active) if a and int(r) in region_n), None)
        state["box"] = box_of(g)
        if state["box"] is not None:
            first = min(b["n"] for b in args.last_boxes)
            say(f"[BOXES] picking BOX {state['box']}" + ("" if state["box"] == first else
                f" (BOX {first} has no safe reachable grasp right now: skipped for this cycle)"))
        # the next boxes of THIS scan are picked without scanning again (up to boxes_per_scan in all)
        groups: dict = {}
        for gr in grasps:
            nb = box_of(gr)
            if nb is not None and nb != state["box"]:
                groups.setdefault(nb, []).append(gr)
        self._queue = [{"n": nb, "grasps": groups[nb]} for nb in sorted(groups)][:max(0, params["boxes_per_scan"] - 1)]

        self._queue_overlay = overlay[0]
        if live and self._queue:
            say(f"[BATCH] this scan: BOX {state['box']} now, then " + ", ".join(f"BOX {q['n']}" for q in self._queue)
                + " without a new scan; then the bin is scanned again")
        return self._after_route(params, live, route, q_now, walls, state, result)

    def _route_from_queue(self, args, say):
        """Next box of the last scan that still has a safe reachable route: (route, box n, q_now, walls) or None.
        Boxes without a route are dropped (the next scan sees them again)."""
        robot, cell = self._robot, self._cell
        while self._queue:
            item = self._queue.pop(0)
            self.ctl.check()
            q_now = [float(v) for v in call("GetActualJointPosDegree", robot.GetActualJointPosDegree())]
            walls = make_arm_walls(robot, args)
            route = choose_route(cell, item["grasps"], args, q_now, self._q_home, walls, say)
            if route is not None:
                return route, item["n"], q_now, walls
            say(f"[BATCH] BOX {item['n']}: no safe reachable grasp now -> skipped (the next scan sees it again)")
        return None

    def _after_route(self, params, live, route, q_now, walls, state, result) -> CycleResult:
        args, say, cell = self.args, self.say, self._cell
        _, g, wps, _ = route
        problem = drop_problem(args, self._q_home, walls)    # home -> drop position -> home, checked BEFORE the pick
        if problem:
            return result("no_route", problem)
        if params["qr_enabled"] and args.qr_scan_pose:         # the swing to the QR scan position, checked BEFORE the pick
            problem = scan_pose_problem(args, cell.reachable(wps.get("via") or wps["lift"], q_now), self._q_home, walls)
            if problem:
                return result("no_route", problem)
        state["grasp"] = {"tcp_mm": [round(float(v), 1) for v in g.tcp], "tilt_deg": round(float(g.tilt_deg), 1),
                          "n_objects": int(g.n_objects)}
        if not live:
            return result("picked", "dry run: route OK, nothing moved", state["qr"],
                          "home image" if state["qr"] else None)
        res = self._pick(params, g, wps, state, result)
        if res.outcome != "picked":
            self._queue = []                       # something went wrong: scan the bin again next cycle
        if res.outcome == "picked" and state.get("box") is not None and self._box_plan:
            for b in self._box_plan:
                if b["n"] == state["box"]:
                    b["done"] = True
            res.detail = f"BOX {state['box']}: {res.detail}"
            left = [b["n"] for b in self._box_plan if not b["done"]]
            say(f"[BOXES] BOX {state['box']} done; " + (f"left: {left}" if left else
                "all numbered boxes picked - the next scan numbers the bin again"))
            if not left:
                self._box_plan = None
                self._queue = []
        return res

    def _pick(self, params, g, wps, state, result) -> CycleResult:
        args, ctl, say, robot, cell = self.args, self.ctl, self.say, self._robot, self._cell
        watch, mv, home = self._movers()
        vac = self._vacuum()
        # 6. pick
        if params["qr_enabled"] and not (state["qr"] and not args.qr_search_always):
            try:                                   # a missing QR camera must not be found out with a parcel in the air
                self._qr_cam.read()
            except RuntimeError as exc:
                return result("failed", f"QR camera not usable ({exc}); nothing was picked. Check the camera index "
                                        "(suction_pick/settings/devices.py, --qr_camera or the page setting)")
        self._phase("pick: hover")
        ctl.check()
        motor = self._motor()
        if motor.enabled:
            motor.on()                             # the pump runs the whole time (stays on between cycles)
        vac.set(False)
        vac.release_off()
        self._holding = False
        if "via" in wps:
            mv("ptp", wps["via"], VEL_TRAVEL, "via (above the walls)")
            mv("lin", wps["pre-grasp"], VEL_TRAVEL, "pre-grasp (hover)")
        else:
            mv("ptp", wps["pre-grasp"], VEL_TRAVEL, "pre-grasp (hover)")
        self._phase("pick: grasp")

        class _Holding:                            # suction is on from here until the release at home
            def set(_, on, active=None):
                vac.set(on, active)
                self._holding = bool(on)
        descend_with_suction(mv, _Holding(), wps, g, args, check=ctl.check)   # suction ON only close to the parcel
        ctl.sleep(args.vacuum_wait, stop_ends=False)
        if args.vacuum_di is not None and call("GetDI", robot.GetDI(args.vacuum_di, 0)) != 1:
            say("[VACUUM] No vacuum confirmed by the sensor input: releasing and backing off.")
            ctl.check()
            vac.release()
            self._holding = False
            mv("lin", wps["pre-grasp"], VEL_LIFT, "back off")
            if "via" in wps:
                mv("lin", wps["via"], VEL_LIFT, "up to via (above the walls)")
            home("home")
            return result("no_vacuum", "no vacuum confirmed after the grasp; released and went home")
        # 7. from here until the parcel is at home the QR camera is read CONTINUOUSLY (background thread): a code seen
        #    at any moment - lifting, raising, swinging, turning, on the way home - ends the search
        data, stage = (list(state["qr"]), "home image") if state["qr"] and not args.qr_search_always else ([], None)
        watcher = None
        if params["qr_enabled"] and not stage:
            qr_dir = (Path(getattr(args, "out_root", None) or OUTPUT_DIR) / f"qr_{time.strftime('%Y%m%d_%H%M%S')}"
                      if self.save_qr_images else None)
            watcher = QRWatcher(self._qr_cam, qr_dir, say=say).start("lift")

        def at(label):                                  # tell the watcher where the robot is now
            if watcher is not None:
                watcher.set_stage(label)

        def seen():
            return bool(watcher is not None and watcher.found)
        try:
            self._phase("lift")
            mv("lin", wps["lift"], VEL_LIFT, "lift")
            if "via" in wps:
                mv("lin", wps["via"], VEL_LIFT, "up to via (above the walls)")
            if stage:
                say(f"[QR] already read before the pick: {data} -> no raise, J6 not rotated, J5 not tilted")
            elif params["qr_enabled"]:
                at("raise")
                if args.qr_raise_mm > 0 and not seen():
                    self._phase("raise")
                    raise_for_scan(robot, cell, args, mv, say)   # higher up before the swing to the scan position
                if seen():                                       # already read while lifting / raising: straight home
                    data, stage = list(watcher.found), watcher.stage
                    say(f"[QR] detected while {stage}: {data} -> no scan position, J6 not rotated, J5 not tilted")
                elif args.qr_scan_pose:
                    at("to the scan position")
                    self._phase("qr: scan position")
                    ctl.check()
                    go_to_scan_pose(robot, cell, args, watch, say)   # away from the side camera; ends with a settle

                def scan(label):
                    at(label)
                    found = watcher.wait(args.qr_timeout, ctl.check)
                    if not found and watcher.error:
                        say(f"[QR] QR camera error: {watcher.error} -> treated as no code (the parcel is still taken home)")
                    return found

                def turn(phase, index, delta, limit):
                    self._phase(phase)
                    ctl.check()
                    return move_joint(robot, cell, index, delta, limit, args.suction_tool,
                                      scaled_vel(args.qr_vel, args), watch)

                j6_turn = {"deg": 0.0}                 # signed turn actually made (the further turn continues it)

                def rotate_j6():
                    if seen():                         # seen during the last moment: no turn
                        return
                    at("J6 turn")
                    j6_turn["deg"] = turn("qr: J6", 5, args.qr_j6_deg, J6_LIMIT)

                def rotate_j6_more():
                    if seen():
                        return False
                    at("J6 further turn")
                    self._phase("qr: J6 further")
                    ctl.check()
                    return turn_j6_more(robot, cell, args, watch, j6_turn["deg"])

                def tilt_cycle():
                    if seen():
                        return
                    at("to the pre-tilt position")
                    self._phase("qr: pre-tilt position")
                    ctl.check()
                    if args.qr_pretilt_pose:
                        go_to_pretilt_pose(robot, cell, args, watch, say)
                    if extra_j5(args) and not seen():  # only without the taught pre-tilt position
                        turn("qr: J5", 4, extra_j5(args), J5_LIMIT)

                self._phase("qr: scan")
                try:
                    if not data:
                        data, stage = qr_sequence(scan, rotate_j6, tilt_cycle, say,
                                                  rotate_j6_more=rotate_j6_more if j6_more_deg(args) else None)
                    if seen() and not data:            # seen while the last move was still running
                        data, stage = list(watcher.found), watcher.stage
                except (Aborted, FenceStop):
                    raise                                  # emergency stop / virtual wall: stop for real
                except Exception as exc:                   # noqa: BLE001 - a failed search must not strand the parcel
                    say(f"[QR] search failed ({type(exc).__name__}: {exc}) -> taking the parcel home anyway")
                    data, stage = [], None
            # 8. home (still looking for the code on the way), hold, release
            at("on the way home")
            self._phase("return home")
            home("home")
            if not data and seen():
                data, stage = list(watcher.found), watcher.stage
                say(f"[QR] detected on the way home: {data}")
        finally:
            if watcher is not None:
                watcher.stop()
                say(f"[QR] continuous scan: {watcher.frames} frame(s) read, "
                    + (f"code {watcher.found} seen at '{watcher.stage}'" if watcher.found else "no code seen"))
        if params["qr_enabled"]:
            self.report("qr", data=list(data), stage=stage)
            _prune_qr_folders(getattr(args, "out_root", None))
        if getattr(args, "drop_pose", True):           # home -> drop position, release, back home for the next pick
            self._phase("to the drop position")
            ctl.check()
            go_to_drop_pose(robot, cell, args, watch, say)
            self._phase("release")
            vac.release()
            self._holding = False
            say(f"[PICK] Released the parcel at the drop position J = {np.round(drop_joints(args), 1).tolist()}.")
            self._phase("return home")
            home("home")
            detail = "picked" if (data or not params["qr_enabled"]) else "picked, but no QR code was seen"
            return result("picked", detail, data, stage)
        self._phase("hold")
        held_full = ctl.sleep(min(args.home_wait, params_mod.MAX_HOLD_S), stop_ends=True)   # a graceful stop ends only the hold
        if not held_full:
            say("[PICK] stop requested: hold at home shortened, the parcel is still released")
        self._phase("release")
        ctl.check()
        vac.release()
        self._holding = False
        say("[PICK] Released the parcel at the home pose.")
        detail = "picked" if (data or not params["qr_enabled"]) else "picked, but no QR code was seen"
        return result("picked", detail, data, stage)

