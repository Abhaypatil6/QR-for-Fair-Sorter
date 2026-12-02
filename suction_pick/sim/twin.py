"""Digital twin of the suction-pick cell: a fake Fairino FR10 and a fake Gemini 2 camera, no hardware.

    robot, camera, scene = make_twin(seed=0, n_parcels=5, time_scale=1.0, qr_stage="lift")

The repo's own code runs on it unchanged: `Cell(robot, 5, 1, ...)`, `home_joints(robot)`, `Fence`,
`CameraSession(camera)` and the real planner (the twin camera sees the parcels, the twin robot's IK
answers the same questions as the controller's).

  TwinRobot   what the repo calls on cube_pick's Robot.RPC. Kinematics = the fitted FR10 model
              (robot/arm.py, 0.00 mm from the controller) with the controller's joint limits. The ACTIVE
              tool is the camera tool 5 like on the real pendant, so GetActualTCPPose / GetInverseKin
              speak in tool-5 poses and Cell._check_convention passes. MoveJ / MoveL block until the
              move is done (like the SDK with the default blend), in real time / time_scale, and keep
              robot_state_pkg.flange_cur_pos / jt_cur_pos live (100 Hz) so the fence thread sees the
              motion. StopMotion() from another thread ends the move within one 10 ms tick.
  TwinScene   oriented-box parcels resting on the saved bin (data/bin.json), seeded; suction physics.
  TwinCamera  ray-cast depth + shaded colour (640 x 480, K of a saved real capture) from the robot's
              flange via the repo's camera calibration, so points land where the real ones would.

Physics-lite (all thresholds are constants below): DO0 on and the suction TCP within ATTACH_TOL_MM of a
parcel's top face (inside its footprint, tool pointing down) -> the parcel is attached and travels with
the TCP; DO0 off -> it is released: at the home pose = delivered (gone), above the bin = dropped back
onto it, anywhere else = lost. The vacuum sensor (any DI) reads 1 while a parcel is held.

CAVEAT (QR code): with the real camera mounting (tool 5, optical axis tilted 22 deg away from the tool)
the wrist camera cannot see a parcel held by the suction cups, so no honest ray-cast can show its label.
The twin therefore follows the contract's stage rule: when it holds (qr_stage 'lift': lifted 40 mm;
'j6' / 'j5': and J6 / J5 turned >= 45 deg from the pick value) a close-up of the held parcel's QR label
is painted over the middle of the BGR image (depth is untouched). 'never' keeps it hidden.

    python -m suction_pick.sim.twin      # self-check, prints PASS / FAIL lines, no GUI
"""

from __future__ import annotations

import itertools
import math
import threading
import time
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from cube_pick.config import CAM_TOOL, SUCTION_TOOL, TOOL_COORDS
from cube_pick.robot.home_pos import HOME_POSE
from cube_pick.robot.pick_cube import CAM_RPY_DEFAULT, T_to_pose, pose_to_T
from suction_pick.robot import arm, workcell
from suction_pick.robot.calibrate import load_cam_calib
from suction_pick.settings.devices import DROP_JOINTS

# ── robot constants ─────────────────────────────────────────────────────
JOINT_LIMITS_DEG = np.array([[-175, 175], [-265, 85], [-160, 160], [-265, 85], [-175, 175], [-175, 175]], float)
JOINT_SPEED_DEG_S = 180.0      # joint speed at vel = 100 %
LINEAR_SPEED_MM_S = 1000.0     # TCP speed at vel = 100 %
ROTATION_SPEED_DEG_S = 180.0   # TCP turning speed at vel = 100 % (MoveL with an orientation change)
ACC_TIME_S = 0.25              # time to reach the cruise speed (trapezoid profile)
TICK_S = 0.01                  # state update / stop-check period (wall clock) = 100 Hz
HOME_SEED = [-42.4, -104.1, -50.0, -133.6, 97.0, 13.8]   # joints of the real robot at HOME_POSE (sim/rviz.py)
MULTI_START = 4                # extra IK starts when the local solve from the reference fails
MAX_JOINT_STEP_DEG = 40.0      # MoveL: larger joint jump between 25 mm samples = configuration change
# Error codes returned like the SDK's. Only 74 (MoveL point error, seen on the real robot) is a real number.
ERR_ARG, ERR_FAULT, ERR_MODE, ERR_IK, ERR_LIMIT, ERR_LINE = -1, 100, 101, 102, 103, 74
ERR_JOINT_POSE = 154           # MoveJ: joint target and Cartesian target (desc_pos) disagree for the named tool

# ── scene / physics constants ───────────────────────────────────────────
ATTACH_TOL_MM = 15.0           # suction TCP this close to a parcel's top face (above or below) -> attached
ATTACH_MAX_TILT_DEG = 40.0     # tool axis vs the parcel's top-face normal
HOME_TOL_MM = 10.0             # flange this close to HOME_POSE = "at home" (delivery point)
DROP_MAX_MM = 250.0            # released this low above the bin surface -> falls back onto it
LIFT_MIN_MM = 40.0             # parcel counts as lifted this far above where it was gripped
QR_TURN_DEG = 45.0             # J6 / J5 turned this far from the pick value ('j6' / 'j5' stages)
QR_STAGES = ("lift", "j6", "j5", "never")
SIZE_RANGE_MM = ((80.0, 160.0), (60.0, 120.0), (40.0, 100.0))   # parcel L x W x H
MIN_LONG_SIDE_MM = 112.0       # a 2-cup grasp (70 mm apart + 30 mm cups) needs one side this long
WALL_MARGIN_MM = 40.0          # parcels stay this far inside the bin outline (the planner keeps clear of walls)
PARCEL_GAP_MM = 15.0           # and this far from each other (gaps are visible in depth)
PALETTE_BGR = ((88, 132, 178), (96, 140, 186), (74, 118, 160), (110, 150, 190), (128, 140, 150), (70, 100, 135))
DEFAULT_BIN = {"corners_base": [[270.21, -1152.73, 301.44], [780.29, -915.17, 303.11],
                                [600.14, -528.24, 285.39], [90.06, -765.79, 283.72]],
               "normal_base": [-0.0202, 0.03635, 0.99913], "size_mm": [562.7, 427.2], "date": "built-in",
               "cut_sides": [], "floor_z": None}   # used only when data/bin.json is missing

# ── camera constants ────────────────────────────────────────────────────
IMAGE_SIZE = (640, 480)        # width, height
GEMINI2_K = np.array([[519.36621094, 0.0, 322.86541748], [0.0, 519.41003418, 239.86889648], [0, 0, 1.0]])
DEPTH_NOISE_MM = 0.5           # sigma of the Gaussian depth noise
DEPTH_RANGE_MM = (150.0, 4000.0)   # outside: depth 0 (invalid), like the sensor
FLOOR_DROP_MM = 450.0          # the floor below the bin board (the board is the only table in view)
FRAME_PERIOD_S = 1 / 30        # read() pace at time_scale 1
LIGHT = np.array([0.35, -0.25, 1.0]) / np.linalg.norm([0.35, -0.25, 1.0])


# ═══ kinematics ═════════════════════════════════════════════════════════
def _wrap_into_limits(q, ref):
    """q with every joint shifted by 360 deg multiples into its limits (nearest to ref); None if impossible."""
    out = np.empty(6)
    for i in range(6):
        lo, hi = JOINT_LIMITS_DEG[i]
        cand = [q[i] + 360.0 * k for k in (-2, -1, 0, 1, 2) if lo - 1e-6 <= q[i] + 360.0 * k <= hi + 1e-6]
        if not cand:
            return None
        out[i] = min(cand, key=lambda c: abs(c - ref[i]))
    return out


@lru_cache(maxsize=1)
def _seed_bank():
    rng = np.random.default_rng(12345)   # fixed: the twin answers the same IK query the same way
    return tuple(rng.uniform(0.8 * JOINT_LIMITS_DEG[:, 0], 0.8 * JOINT_LIMITS_DEG[:, 1], size=(MULTI_START, 6)))


def solve_ik(T_flange, ref, multi_start=True):
    """Joints (deg, inside the limits) putting the flange at T_flange, the solution nearest to `ref`;
    None if there is none. Like the controller: first near ref, other configurations only if that fails."""
    ref = np.asarray(ref, float)
    shoulder = np.array([0.0, 0.0, arm.FR10_DH["d1"]])
    if np.linalg.norm(T_flange[:3, 3] - shoulder) > 1600.0:   # beyond reach: skip the slow solver
        return None
    q = arm.ik(T_flange, ref)
    q = None if q is None else _wrap_into_limits(q, ref)
    if q is not None or not multi_start:
        return q
    best = None
    for seed in _seed_bank():
        cand = arm.ik(T_flange, seed)
        cand = None if cand is None else _wrap_into_limits(cand, ref)
        if cand is not None and (best is None or np.abs(cand - ref).max() < np.abs(best - ref).max()):
            best = cand
    return best


@lru_cache(maxsize=1)
def default_start_joints():
    """Joints that put the flange at HOME_POSE (multi-start from the real home joints, cached)."""
    q = solve_ik(pose_to_T(HOME_POSE), HOME_SEED)
    if q is None:
        raise RuntimeError("The FR10 model has no IK solution for HOME_POSE.")
    return tuple(float(v) for v in q)


def _trapezoid(t, total, ramp):
    """Fraction of the path done after t s of a move lasting `total` s with `ramp` s of acceleration."""
    if t <= 0:
        return 0.0
    if t >= total:
        return 1.0
    v = 1.0 / (total - ramp)
    if t < ramp:
        return 0.5 * v * t * t / ramp
    if t < total - ramp:
        return 0.5 * v * ramp + v * (t - ramp)
    return 1.0 - 0.5 * v * (total - t) ** 2 / ramp


# ═══ scene ══════════════════════════════════════════════════════════════
@dataclass(eq=False)
class Parcel:
    id: int
    size: np.ndarray        # (L, W, H) mm along the box x / y / z axes
    T: np.ndarray           # 4x4 pose of the box centre, base frame, mm
    bgr: tuple
    qr: str                 # text of its QR label
    uv: tuple = (0.0, 0.0)  # footprint centre in bin-plane coordinates (mm) and yaw (rad), for the overlap test
    yaw: float = 0.0


@dataclass(eq=False)
class _Held:
    parcel: Parcel
    T_tcp_parcel: np.ndarray   # parcel pose in the suction-TCP frame (rigid while held)
    z0: float                  # TCP height when gripped, mm
    joints0: np.ndarray        # joints when gripped (the 'j6' / 'j5' stages measure from here)


def _rect_corners(c, half, ang):
    ax, ay = np.array([math.cos(ang), math.sin(ang)]), np.array([-math.sin(ang), math.cos(ang)])
    return np.array([c + sx * half[0] * ax + sy * half[1] * ay for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def _rects_overlap(a, b, gap):
    """Separating-axis test of two (centre, half sizes, angle) rectangles grown by gap / 2 each."""
    pa = _rect_corners(a[0], a[1] + gap / 2, a[2])
    pb = _rect_corners(b[0], b[1] + gap / 2, b[2])
    for ang in (a[2], a[2] + math.pi / 2, b[2], b[2] + math.pi / 2):
        ax = np.array([math.cos(ang), math.sin(ang)])
        if (pa @ ax).max() < (pb @ ax).min() or (pb @ ax).max() < (pa @ ax).min():
            return False
    return True


class TwinScene:
    """Parcels on the saved bin, the held parcel and the delivered ones. Thread-safe (the camera renders
    from another thread). Parcels are flat boxes: random size, yaw and place, fully inside the bin
    outline (WALL_MARGIN_MM), not touching each other, resting on the bin plane from data/bin.json."""

    def __init__(self, bin_=None, n_parcels=5, seed=0, qr_stage="lift"):
        if qr_stage not in QR_STAGES:
            raise ValueError(f"qr_stage must be one of {QR_STAGES}")
        self.qr_stage = qr_stage
        self.bin = bin_ or workcell.load() or dict(DEFAULT_BIN)
        C = np.asarray(self.bin["corners_base"], float)
        n = np.asarray(self.bin["normal_base"], float)
        self.normal = (n if n[2] > 0 else -n) / np.linalg.norm(n)
        self.origin = C.mean(axis=0)                           # same plane the planner uses as 'table'
        e1 = C[1] - C[0]
        e1 = (e1 - (e1 @ self.normal) * self.normal) / np.linalg.norm(e1 - (e1 @ self.normal) * self.normal)
        self.e1, self.e2 = e1, np.cross(self.normal, e1)
        self.outline = np.column_stack([(C - self.origin) @ self.e1, (C - self.origin) @ self.e2])   # (4, 2)
        u, v = self.outline[1] - self.outline[0], self.outline[2] - self.outline[1]
        self._winding = 1.0 if u[0] * v[1] - u[1] * v[0] > 0 else -1.0
        self._rng = np.random.default_rng(seed)
        self._lock = threading.RLock()
        self._parcels: list[Parcel] = []
        self._held: _Held | None = None
        self._delivered: list[Parcel] = []
        self._lost = 0
        self._next_id = 1
        self.version = 0                                       # +1 on every change (the camera caches by it)
        self._place(n_parcels)

    # -- geometry ------------------------------------------------------------------------
    def to_plane(self, p):
        """(u, v, height above the bin plane) of base-frame points."""
        d = np.atleast_2d(p) - self.origin
        return np.column_stack([d @ self.e1, d @ self.e2, d @ self.normal])

    def inside_bin(self, uv, margin=0.0):
        """True if the 2D points (plane coordinates) are inside the outline, `margin` mm from every edge."""
        uv = np.atleast_2d(uv)
        ok = np.ones(len(uv), bool)
        for i in range(4):
            a, b = self.outline[i], self.outline[(i + 1) % 4]
            cross = (b[0] - a[0]) * (uv[:, 1] - a[1]) - (b[1] - a[1]) * (uv[:, 0] - a[0])
            ok &= self._winding * cross / np.linalg.norm(b - a) >= margin
        return ok

    def _parcel_at(self, uv, ang, size, bgr, old=None):
        """A flat parcel at plane position uv, yaw ang (a dropped parcel keeps its id and QR text via `old`)."""
        x = math.cos(ang) * self.e1 + math.sin(ang) * self.e2
        T = np.eye(4)
        T[:3, :3] = np.column_stack([x, np.cross(self.normal, x), self.normal])
        T[:3, 3] = self.origin + uv[0] * self.e1 + uv[1] * self.e2 + self.normal * size[2] / 2
        return Parcel(old.id if old else 0, np.asarray(size, float), T, bgr, old.qr if old else "",
                      (float(uv[0]), float(uv[1])), float(ang))

    def _sample(self, count):
        """Up to `count` new random parcels that fit in the bin among the existing ones and each other."""
        lo, hi = self.outline.min(axis=0), self.outline.max(axis=0)
        new = []
        for _ in range(count):
            for _try in range(300):
                size = [self._rng.uniform(*r) for r in SIZE_RANGE_MM]
                ang, c = self._rng.uniform(-math.pi / 2, math.pi / 2), self._rng.uniform(lo, hi)
                bgr = PALETTE_BGR[int(self._rng.integers(len(PALETTE_BGR)))]
                rect = (c, np.array(size[:2]) / 2, ang)
                if max(size[:2]) < MIN_LONG_SIDE_MM or not self.inside_bin(_rect_corners(*rect), WALL_MARGIN_MM).all():
                    continue
                if not any(_rects_overlap(rect, (np.array(q.uv), q.size[:2] / 2, q.yaw), PARCEL_GAP_MM)
                           for q in self._parcels + new):
                    new.append(self._parcel_at(c, ang, size, bgr))
                    break
        return new

    def _place(self, count):
        """Add `count` random parcels; random packing can jam, so a failed draw is repeated (up to 20 times)
        and the best one kept. Returns how many fitted."""
        with self._lock:
            best = []
            for _ in range(20):
                new = self._sample(count)
                best = new if len(new) > len(best) else best
                if len(best) == count:
                    break
            for p in best:
                p.id, p.qr = self._next_id, f"TWIN-{self._next_id:03d}"
                self._next_id += 1
            self._parcels += best
            self.version += 1
            return len(best)

    # -- public state --------------------------------------------------------------------
    def refill(self, n):
        """Top the bin up to n parcels (never removes any; a held parcel is not 'in the bin'). Returns how
        many were added (fewer than asked if the bin is full)."""
        with self._lock:
            return self._place(max(0, int(n) - len(self._parcels)))

    def parcels_in_bin(self):
        with self._lock:
            return len(self._parcels)

    def delivered(self):
        with self._lock:
            return len(self._delivered)

    def lost(self):
        with self._lock:
            return self._lost

    def is_held(self):
        with self._lock:
            return self._held is not None

    def delivered_qr(self):
        with self._lock:
            return [p.qr for p in self._delivered]

    def parcels(self):
        """Copies of the parcels resting in the bin (Parcel objects are never mutated)."""
        with self._lock:
            return list(self._parcels)

    def render_objects(self, T_tcp):
        """[(Parcel, 4x4 pose)] of everything to draw: the parcels in the bin and the held one at its attached pose."""
        with self._lock:
            out = [(p, p.T) for p in self._parcels]
            if self._held is not None:
                out.append((self._held.parcel, T_tcp @ self._held.T_tcp_parcel))
            return out

    def qr_text(self, joints, tcp_z):
        """Text of the held parcel's QR label if the stage rule makes it readable now, else None."""
        with self._lock:
            h = self._held
            if h is None or self.qr_stage == "never" or tcp_z - h.z0 < LIFT_MIN_MM:
                return None
            if self.qr_stage != "lift":
                i = 5 if self.qr_stage == "j6" else 4
                turned = (joints[i] - h.joints0[i] + 180.0) % 360.0 - 180.0
                if abs(turned) < QR_TURN_DEG:
                    return None
            return h.parcel.qr

    # -- suction physics (called by TwinRobot at every state update and IO change) ------------
    def step(self, T_tcp, joints, suction, at_home):
        with self._lock:
            if suction and self._held is None:
                self._try_attach(T_tcp, joints)
            elif not suction and self._held is not None:
                self._release(T_tcp, at_home)

    def _try_attach(self, T_tcp, joints):
        tcp, down = T_tcp[:3, 3], T_tcp[:3, 2]                 # tool Z points into the parcel
        for p in self._parcels:
            local = p.T[:3, :3].T @ (tcp - p.T[:3, 3])
            L, W, H = p.size
            if (abs(local[0]) <= L / 2 and abs(local[1]) <= W / 2 and abs(local[2] - H / 2) <= ATTACH_TOL_MM
                    and -down @ p.T[:3, 2] >= math.cos(math.radians(ATTACH_MAX_TILT_DEG))):
                T = p.T.copy()                                  # the cups pull it up / press it onto the TCP
                T[:3, 3] = tcp - p.T[:3, :3] @ [local[0], local[1], H / 2]
                self._held = _Held(p, np.linalg.inv(T_tcp) @ T, float(tcp[2]), np.array(joints, float))
                self._parcels.remove(p)
                self.version += 1
                return

    def _release(self, T_tcp, at_home):
        h, self._held = self._held, None
        p, T = h.parcel, T_tcp @ h.T_tcp_parcel
        u, v, height = self.to_plane(T[:3, 3])[0]
        if at_home:
            self._delivered.append(p)
        elif self.inside_bin([u, v]).all() and height - p.size[2] / 2 <= DROP_MAX_MM:
            ang = math.atan2(T[:3, 0] @ self.e2, T[:3, 0] @ self.e1)      # falls flat, keeps its yaw
            self._parcels.append(self._parcel_at((u, v), ang, p.size, p.bgr, old=p))
        else:
            self._lost += 1
        self.version += 1


# ═══ robot ══════════════════════════════════════════════════════════════
class _StatePkg:
    """The fields of Fairino's RobotStatePkg that this repo (and the fence thread) reads. Lists are
    REPLACED, never edited in place, so a reader on another thread always gets a whole pose."""

    def __init__(self):
        self.program_state, self.robot_state, self.robot_mode = 1, 1, 0     # 0 = automatic
        self.main_code = self.sub_code = 0
        self.jt_cur_pos, self.tl_cur_pos, self.flange_cur_pos = [0.0] * 6, [0.0] * 6, [0.0] * 6
        self.tool, self.user, self.motion_done = 0, 0, 1
        self.cl_dgt_output_h = self.cl_dgt_output_l = self.tl_dgt_output_l = 0
        self.cl_dgt_input_h = self.cl_dgt_input_l = self.tl_dgt_input_l = 0
        self.EmergencyStop = self.collisionState = 0
        self.safety_stop0_state = self.safety_stop1_state = 0


class TwinRobot:
    """Fake Fairino RPC object. Every call the repo makes returns what the SDK returns (err, or
    (err, value)). `time_scale` 1 = real-time speeds, 20 = 20x faster (tests); change it any time.
    `commands` logs (time, name, summary) of every motion / IO / mode / fault-reset command received."""

    def __init__(self, scene, time_scale=1.0, start_joints=None, active_tool=CAM_TOOL, vacuum_di=range(16)):
        self.scene, self.time_scale, self.vacuum_di = scene, float(time_scale), tuple(vacuum_di)
        self.tools = {k: pose_to_T(v) for k, v in TOOL_COORDS.items()}
        self.commands: list[tuple[float, str, str]] = []
        self.robot_state_pkg = _StatePkg()
        self._lock = threading.RLock()          # state + stop bookkeeping
        self._motion_lock = threading.Lock()    # one move at a time, like the controller's queue
        self._stop_evt, self._stop_gen, self._moving = threading.Event(), 0, False
        self._do, self._tool_do = [0] * 16, [0, 0]
        self.set_active_tool(active_tool)
        self.teleport(default_start_joints() if start_joints is None else start_joints)

    # -- state -----------------------------------------------------------------------------
    def set_active_tool(self, tool_id):
        """Switch the tool active on the 'pendant' (GetTCPOffset / IK / GetActualTCPPose follow it)."""
        if tool_id not in self.tools:
            raise KeyError(f"tool {tool_id} not in TOOL_COORDS")
        self._tool_id = tool_id
        self.robot_state_pkg.tool = tool_id
        if hasattr(self, "_q"):
            self._publish(self._q)

    def teleport(self, q):
        """Put the arm at joints q instantly (no motion, no checks except the limits)."""
        q = np.asarray(q, float)
        if len(q) != 6 or ((q < JOINT_LIMITS_DEG[:, 0]) | (q > JOINT_LIMITS_DEG[:, 1])).any():
            raise ValueError("start joints missing or outside the joint limits")
        self._publish(q)

    def _publish(self, q):
        """Store joints q and the poses derived from them; run the suction physics."""
        T = arm.fk_frames(q)[-1]
        st = self.robot_state_pkg
        with self._lock:
            self._q, self._T_flange = np.array(q, float), T
            st.jt_cur_pos, st.flange_cur_pos = [float(v) for v in q], [float(v) for v in T_to_pose(T)]
            st.tl_cur_pos = [float(v) for v in T_to_pose(T @ self.tools[self._tool_id])]
        self._physics()

    def _physics(self):
        T = self._T_flange
        suction = bool(self._do[0] or self._tool_do[0])
        at_home = bool(np.linalg.norm(T[:3, 3] - HOME_POSE[:3]) < HOME_TOL_MM
                       or np.max(np.abs(self._q - DROP_JOINTS)) < 1.0)   # home or the drop position = delivered
        self.scene.step(T @ self.tools[SUCTION_TOOL], self._q, suction, at_home)
        ok = 0xFF if (suction and self.scene.is_held()) else 0   # vacuum sensor: 1 while a parcel is held
        st = self.robot_state_pkg
        st.cl_dgt_input_l = sum(1 << i for i in self.vacuum_di if i < 8) & ok
        st.cl_dgt_input_h = sum(1 << (i - 8) for i in self.vacuum_di if 8 <= i < 16) & ok
        st.tl_dgt_input_l = sum(1 << (i + 1) for i in self.vacuum_di if i < 2) & ok

    def flange_T(self):
        """4x4 flange pose in the base frame (mm), the latest published (lock-free, any thread)."""
        return self._T_flange

    def tcp_T(self, tool_id=SUCTION_TOOL):
        return self._T_flange @ self.tools[tool_id]

    def _log(self, name, detail=""):
        with self._lock:
            self.commands.append((time.monotonic(), name, detail))

    def inject_fault(self, main=1, sub=33):
        """Raise a controller fault (stops a running move; motion is refused until ResetAllError)."""
        with self._lock:
            self.robot_state_pkg.main_code, self.robot_state_pkg.sub_code = int(main), int(sub)
            self._stop_gen += 1
            self._stop_evt.set()

    def ResetAllError(self):
        self._log("ResetAllError")
        self.robot_state_pkg.main_code = self.robot_state_pkg.sub_code = 0
        return 0

    def Mode(self, state):
        """0 = automatic, 1 = manual (motion is refused in manual). Never use ensure_automatic() on a
        twin in manual mode: it would talk to the real controller's IP."""
        self._log("Mode", str(state))
        self.robot_state_pkg.robot_mode = int(state)
        return 0

    # -- reads (no RPC, like the SDK: they come from the status packet) -----------------------
    def GetActualJointPosDegree(self, flag=1):
        return 0, list(self.robot_state_pkg.jt_cur_pos)

    def GetActualToolFlangePose(self, flag=1):
        return 0, list(self.robot_state_pkg.flange_cur_pos)

    def GetActualTCPPose(self, flag=1):
        return 0, list(self.robot_state_pkg.tl_cur_pos)

    def GetActualTCPNum(self, flag=1):
        return 0, self._tool_id

    def GetTCPOffset(self, flag=1):
        return 0, [float(v) for v in TOOL_COORDS[self._tool_id]]

    def GetRobotMotionDone(self):
        return 0, self.robot_state_pkg.motion_done

    def GetRobotErrorCode(self):
        return 0, [self.robot_state_pkg.main_code, self.robot_state_pkg.sub_code]

    def GetForwardKin(self, joint_pos):
        """Pose of the ACTIVE tool for joints (error ERR_LIMIT outside the joint limits)."""
        q = np.asarray(joint_pos, float)
        if len(q) != 6:
            return ERR_ARG, None
        if ((q < JOINT_LIMITS_DEG[:, 0]) | (q > JOINT_LIMITS_DEG[:, 1])).any():
            return ERR_LIMIT, None
        return 0, T_to_pose(arm.fk_frames(q)[-1] @ self.tools[self._tool_id])

    def _inverse(self, pose, ref):
        """IK of a pose of the ACTIVE tool (that is what the controller does; the repo re-expresses poses)."""
        if len(pose) != 6 or len(ref) != 6:
            return ERR_ARG, None
        q = solve_ik(pose_to_T(pose) @ np.linalg.inv(self.tools[self._tool_id]), ref)
        return (0, [float(v) for v in q]) if q is not None else (ERR_IK, None)

    def GetInverseKin(self, type, desc_pos, config=-1):
        return (self._inverse(desc_pos, self._q) if int(type) == 0 else (ERR_ARG, None))

    def GetInverseKinRef(self, type, desc_pos, joint_pos_ref):
        return (self._inverse(desc_pos, joint_pos_ref) if int(type) == 0 else (ERR_ARG, None))

    # -- IO ---------------------------------------------------------------------------------
    def _set_output(self, box, port, status):
        port, status = int(port), int(status)
        size = 16 if box else 2
        if not 0 <= port < size or status not in (0, 1):
            return ERR_ARG
        with self._lock:
            bits = self._do if box else self._tool_do
            bits[port] = status
            st = self.robot_state_pkg
            if box:
                st.cl_dgt_output_l = sum(b << i for i, b in enumerate(self._do[:8]))
                st.cl_dgt_output_h = sum(b << i for i, b in enumerate(self._do[8:]))
            else:
                st.tl_dgt_output_l = sum(b << i for i, b in enumerate(self._tool_do))
        self._physics()
        return 0

    def SetDO(self, id, status, smooth=0, block=0):
        self._log("SetDO", f"{int(id)}={int(status)}")
        return self._set_output(True, id, status)

    def SetToolDO(self, id, status, smooth=0, block=0):
        self._log("SetToolDO", f"{int(id)}={int(status)}")
        return self._set_output(False, id, status)

    def GetDI(self, id, block=0):
        st, i = self.robot_state_pkg, int(id)
        if 0 <= i < 8:
            return 0, (st.cl_dgt_input_l >> i) & 1
        return (0, (st.cl_dgt_input_h >> (i - 8)) & 1) if 8 <= i < 16 else (-1, None)

    def GetToolDI(self, id, block=0):
        i = int(id)
        return (0, (self.robot_state_pkg.tl_dgt_input_l >> (i + 1)) & 1) if 0 <= i < 2 else (-1, None)

    def GetDO(self):
        return 0, [self.robot_state_pkg.cl_dgt_output_h, self.robot_state_pkg.cl_dgt_output_l]

    def GetToolDO(self):
        return 0, self.robot_state_pkg.tl_dgt_output_l

    # -- motion -----------------------------------------------------------------------------
    def stop_motion(self):
        """Stop the running move (any thread). The blocked MoveJ / MoveL returns normally; moves queued
        behind it are dropped (like the controller); a move started afterwards works again."""
        self._log("StopMotion")
        with self._lock:
            self._stop_gen += 1
            self._stop_evt.set()
        return True

    def StopMotion(self):
        self.stop_motion()
        return 0

    def _precheck(self):
        st = self.robot_state_pkg
        if st.main_code or st.sub_code or st.EmergencyStop:
            return ERR_FAULT
        return ERR_MODE if st.robot_mode != 0 else 0

    def _execute(self, q_at, t_const, gen):
        """Run a move in the caller's thread: publish q_at(fraction) every TICK_S until done or stopped."""
        if t_const < 1e-6:
            return 0
        ramp = min(ACC_TIME_S, t_const)
        total = t_const + ramp
        st = self.robot_state_pkg
        with self._motion_lock:
            with self._lock:
                if gen != self._stop_gen:        # a stop arrived while this command was in flight / queued
                    return 0
                self._stop_evt.clear()
                self._moving, st.motion_done, st.robot_state = True, 0, 2
            t0 = time.monotonic()
            try:
                while not self._stop_evt.is_set():
                    s = _trapezoid((time.monotonic() - t0) * self.time_scale, total, ramp)
                    self._publish(q_at(s))
                    if s >= 1.0:
                        break
                    self._stop_evt.wait(TICK_S)
            finally:
                with self._lock:
                    self._moving, st.motion_done, st.robot_state = False, 1, 1
        return 0

    def MoveJ(self, joint_pos, tool, user, desc_pos=None, vel=20.0, acc=0.0, ovl=100.0, exaxis_pos=None,
              blendT=-1.0, offset_flag=0, offset_pos=None):
        gen = self._stop_gen
        self._log("MoveJ", f"vel {vel}")
        if err := self._precheck():
            return err
        q1, q0 = np.asarray(joint_pos, float), self._q.copy()
        if len(q1) != 6 or not 0 < float(vel) <= 100:
            return ERR_ARG
        if ((q1 < JOINT_LIMITS_DEG[:, 0]) | (q1 > JOINT_LIMITS_DEG[:, 1])).any():
            return ERR_LIMIT
        if int(tool) not in self.tools:
            return ERR_ARG
        # Like the real SDK + controller: without desc_pos the SDK fills it in with the forward kinematics of the
        # ACTIVE tool; the controller refuses (154) if it is not where `tool` ends up at those joints. The tool of
        # a motion becomes the active tool (the real controller reported tool 0 after the move home).
        T_named = arm.fk_frames(q1)[-1] @ self.tools[int(tool)]
        T_desc = pose_to_T(desc_pos) if desc_pos is not None and any(desc_pos) else \
            arm.fk_frames(q1)[-1] @ self.tools[self._tool_id]
        if np.linalg.norm(T_named[:3, 3] - T_desc[:3, 3]) > 1.0:
            return ERR_JOINT_POSE
        t_const = np.abs(q1 - q0).max() / (float(vel) / 100.0 * JOINT_SPEED_DEG_S)
        err = self._execute(lambda s: q0 + s * (q1 - q0), t_const, gen)
        if err == 0 and int(tool) != self._tool_id:
            self.set_active_tool(int(tool))
        return err

    def MoveL(self, desc_pos, tool, user, joint_pos=(0.0,) * 6, vel=20.0, acc=0.0, ovl=100.0, blendR=-1.0,
              blendMode=0, exaxis_pos=None, search=0, offset_flag=0, offset_pos=None, oacc=100.0, config=-1,
              velAccParamMode=0, overSpeedStrategy=0, speedPercent=10):
        """Straight TCP line (the TCP of `tool`, orientation interpolated) to desc_pos. Like the SDK: with
        joint_pos all zero the target joints come from the IK of the ACTIVE tool, and a target whose joints
        do not put `tool` at desc_pos is refused with error 74 (the case cube_pick's Cell.move works around)."""
        gen = self._stop_gen
        self._log("MoveL", f"vel {vel} tool {tool}")
        if err := self._precheck():
            return err
        if len(desc_pos) != 6 or int(tool) not in self.tools or not 0 < float(vel) <= 100:
            return ERR_ARG
        T_tool, q0 = self.tools[int(tool)], self._q.copy()
        T1 = pose_to_T(desc_pos)
        if not any(joint_pos):
            err, joint_pos = self._inverse(T_to_pose(T1 @ np.linalg.inv(T_tool) @ self.tools[self._tool_id]), q0)
            if err:
                return ERR_LINE
        q_t = np.asarray(joint_pos, float)
        T_check = arm.fk_frames(q_t)[-1] @ T_tool
        d_rot = Rotation.from_matrix(T_check[:3, :3].T @ T1[:3, :3]).magnitude()
        if np.linalg.norm(T_check[:3, 3] - T1[:3, 3]) > 1.0 or math.degrees(d_rot) > 0.5:
            return ERR_LINE
        T0 = arm.fk_frames(q0)[-1] @ T_tool
        length = float(np.linalg.norm(T1[:3, 3] - T0[:3, 3]))
        turn = math.degrees(Rotation.from_matrix(T0[:3, :3].T @ T1[:3, :3]).magnitude())
        n = int(min(60, max(2, math.ceil(max(length / 25.0, turn / 5.0)) + 1)))
        slerp = Slerp([0, 1], Rotation.from_matrix([T0[:3, :3], T1[:3, :3]]))
        qs = [q0]
        for t in np.linspace(0, 1, n)[1:]:               # IK along the line, each sample near the previous
            Tt = np.eye(4)
            Tt[:3, :3], Tt[:3, 3] = slerp(t).as_matrix(), T0[:3, 3] + t * (T1[:3, 3] - T0[:3, 3])
            q = solve_ik(Tt @ np.linalg.inv(T_tool), qs[-1], multi_start=False)
            if q is None:
                return ERR_LINE
            qs.append(q)
        qs[-1] = q_t if np.abs(qs[-1] - q_t).max() < 20.0 else qs[-1]
        if max(np.abs(b - a).max() for a, b in zip(qs, qs[1:])) > MAX_JOINT_STEP_DEG or qs[-1] is not q_t:
            self.inject_fault(1, 33)                      # joint configuration changed along the line
            return ERR_FAULT
        qs = np.array(qs)

        def q_at(s):
            x = s * (n - 1)
            i = min(int(x), n - 2)
            return qs[i] + (x - i) * (qs[i + 1] - qs[i])
        v = float(vel) / 100.0
        err = self._execute(q_at, max(length / (v * LINEAR_SPEED_MM_S), turn / (v * ROTATION_SPEED_DEG_S)), gen)
        if err == 0 and int(tool) != self._tool_id:     # the tool of a motion becomes the active tool
            self.set_active_tool(int(tool))
        return err


# ═══ camera ═════════════════════════════════════════════════════════════
def _qr_close_up(text):
    """BGR close-up of a parcel face with a white label carrying the QR code (painted over the image)."""
    qr = cv2.resize(cv2.QRCodeEncoder.create().encode(text), (230, 230), interpolation=cv2.INTER_NEAREST)
    tile = np.full((310, 390, 3), (120, 160, 190), np.uint8)
    tile[25:285, 65:325] = 255
    tile[40:270, 80:310] = cv2.cvtColor(qr, cv2.COLOR_GRAY2BGR)
    return tile


class TwinCamera:
    """Gemini 2 stand-in: read() -> (bgr uint8, depth_m float32, received_ns) like OrbbecCamera.read, ray-cast
    from the robot's current flange pose through the repo's camera calibration. Depth is z in metres
    (0 = no measurement), colour is shaded per object. Noise-free renders are cached per (flange pose,
    scene version, QR state), so the many frames of one capture cost a few ms each."""

    def __init__(self, robot, scene, T_flange_optical=None, noise_mm=DEPTH_NOISE_MM, seed=0, realtime=True):
        self.robot, self.scene, self.noise_mm, self.realtime = robot, scene, noise_mm, realtime
        self.K = GEMINI2_K.copy()
        if T_flange_optical is None:
            rpy, xyz, _ = load_cam_calib(CAM_RPY_DEFAULT, TOOL_COORDS[CAM_TOOL][:3])   # as pick.py run() does
            T_flange_optical = pose_to_T([*xyz, *rpy])
        self.T_flange_optical = np.asarray(T_flange_optical, float)
        self.stop_calls = 0
        self._rng = np.random.default_rng(seed)
        w, h = IMAGE_SIZE
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        self._rays = np.dstack([(u - self.K[0, 2]) / self.K[0, 0], (v - self.K[1, 2]) / self.K[1, 1],
                                np.ones_like(u, float)]).astype(np.float32)        # z = 1: t is the depth
        self._texture = self._rng.normal(0, 3.0, (h, w, 1)).astype(np.float32)
        self._cache_key, self._cache = None, None
        self._lock = threading.Lock()

    def stop(self):
        """Counts the call; there is no device to release, so read() keeps working (a CameraSession may reuse it)."""
        self.stop_calls += 1

    def T_base_cam(self):
        return self.robot.flange_T() @ self.T_flange_optical

    def read(self):
        if self.realtime:
            time.sleep(FRAME_PERIOD_S / max(self.robot.time_scale, 1e-6))
        T_flange = self.robot.flange_T()
        T_tcp = T_flange @ self.robot.tools[SUCTION_TOOL]
        qr = self.scene.qr_text(self.robot._q, T_tcp[2, 3])
        key = (tuple(np.round(T_flange[:3, :], 4).ravel()), self.scene.version, qr)
        with self._lock:
            if key != self._cache_key:
                self._cache, self._cache_key = self.render(T_flange @ self.T_flange_optical, T_tcp, qr), key
            depth_mm, base_bgr = self._cache
        valid = depth_mm > 0
        depth = np.where(valid, depth_mm + self._rng.normal(0, self.noise_mm, depth_mm.shape), 0.0)
        bgr = base_bgr.astype(np.float32) + self._rng.normal(0, 1.5, base_bgr.shape).astype(np.float32)
        return np.clip(bgr, 0, 255).astype(np.uint8), (depth * 1e-3).astype(np.float32), time.time_ns()

    # -- ray casting -------------------------------------------------------------------------
    def render(self, T_cam, T_tcp, qr=None):
        """Noise-free (depth_mm float32 (H, W), bgr uint8) of the scene seen from camera pose T_cam."""
        sc = self.scene
        h, w = self._rays.shape[:2]
        o = T_cam[:3, 3]
        D = (self._rays.reshape(-1, 3) @ T_cam[:3, :3].T.astype(np.float32)).reshape(h, w, 3)
        depth = np.full((h, w), np.inf, np.float32)
        owner = np.zeros((h, w), np.int16)                  # 0 nothing, 1 floor, 2 board, 3+ parcels
        normal = np.zeros((h, w, 3), np.float32)
        albedo = [(0, 0, 0), (100, 102, 104), (118, 152, 180)]

        def hit_plane(point, n, own, inside_bin_only):
            den = D @ n.astype(np.float32)
            with np.errstate(divide="ignore", invalid="ignore"):
                t = ((point - o) @ n) / den
            ok = (den < -1e-6) & (t > 0) & (t < depth)
            if inside_bin_only:
                idx = np.flatnonzero(ok)
                P = o + t.reshape(-1)[idx, None] * D.reshape(-1, 3)[idx]
                ok.reshape(-1)[idx[~sc.inside_bin(sc.to_plane(P)[:, :2])]] = False
            depth[ok], owner[ok], normal[ok] = t[ok], own, n

        hit_plane(sc.origin - FLOOR_DROP_MM * sc.normal, sc.normal, 1, False)
        hit_plane(sc.origin, sc.normal, 2, True)
        for k, (p, T) in enumerate(sc.render_objects(T_tcp)):
            albedo.append(p.bgr)
            self._hit_box(D, T_cam, T, p.size / 2, k + 3, depth, owner, normal)
        shade = 0.45 + 0.55 * np.clip(normal @ LIGHT.astype(np.float32), 0.0, 1.0)
        bgr = np.clip(np.array(albedo, np.float32)[owner] * shade[..., None] + self._texture, 0, 255).astype(np.uint8)
        if qr:
            tile = _qr_close_up(qr)
            y0, x0 = (h - tile.shape[0]) // 2, (w - tile.shape[1]) // 2
            bgr[y0:y0 + tile.shape[0], x0:x0 + tile.shape[1]] = tile
        depth[~np.isfinite(depth) | (depth < DEPTH_RANGE_MM[0]) | (depth > DEPTH_RANGE_MM[1])] = 0.0
        return depth, bgr

    def _hit_box(self, D, T_cam, T, half, own, depth, owner, normal):
        """Slab-method ray / oriented-box intersection, run only on the box's pixel window."""
        K, (h, w) = self.K, depth.shape
        Rb, c, o = T[:3, :3], T[:3, 3], T_cam[:3, 3]
        corners = c + (np.array(list(itertools.product((-1.0, 1.0), repeat=3))) * half) @ Rb.T
        cam = (corners - o) @ T_cam[:3, :3]                  # box corners in the camera frame
        y0, y1, x0, x1 = 0, h, 0, w                          # whole image if a corner is behind the lens
        if (cam[:, 2] > 1.0).all():
            u, v = K[0, 0] * cam[:, 0] / cam[:, 2] + K[0, 2], K[1, 1] * cam[:, 1] / cam[:, 2] + K[1, 2]
            x0, x1 = max(0, int(u.min()) - 2), min(w, int(u.max()) + 3)
            y0, y1 = max(0, int(v.min()) - 2), min(h, int(v.max()) + 3)
            if x0 >= x1 or y0 >= y1:
                return
        win = (slice(y0, y1), slice(x0, x1))                 # basic slices: the views below write through
        Db = D[win] @ Rb.astype(np.float32)                  # ray directions in the box frame
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (-half - Rb.T @ (o - c)) / Db, (half - Rb.T @ (o - c)) / Db
        tnear, tfar = np.minimum(t1, t2), np.maximum(t1, t2)
        t_in, t_out = tnear.max(axis=2), tfar.min(axis=2)
        dw, ow, nw = depth[win], owner[win], normal[win]
        ok = (t_out >= t_in) & (t_in > 1.0) & (t_in < dw)
        axis = tnear.argmax(axis=2)                          # the face the ray enters through
        sign = -np.sign(np.take_along_axis(Db, axis[..., None], 2)[..., 0])
        n_world = (np.eye(3, dtype=np.float32)[axis] * sign[..., None]) @ Rb.T.astype(np.float32)
        dw[ok], ow[ok], nw[ok] = t_in[ok], own, n_world[ok]


# ═══ assembly + self-check ═══════════════════════════════════════════════
def make_twin(seed=0, n_parcels=5, time_scale=1.0, qr_stage="lift", bin_=None):
    """(robot, camera, scene) wired together: the camera follows the robot, the robot moves the parcels."""
    scene = TwinScene(bin_, n_parcels, seed, qr_stage)
    robot = TwinRobot(scene, time_scale)
    return robot, TwinCamera(robot, scene, seed=seed), scene


def top_of(parcel):
    """Centre of a parcel's top face and its outward normal (base frame): what a perfect planner would pick."""
    return parcel.T[:3, 3] + parcel.T[:3, 2] * parcel.size[2] / 2, parcel.T[:3, 2]


def _selfcheck():
    """[(name, ok, detail)]: a fast end-to-end smoke test of the twin (the unit tests go deeper)."""
    from cube_pick.robot.home_pos import home_joints, home_pos
    from cube_pick.robot.pick_cube import Cell
    from suction_pick.vision.geometry import depth_to_points, transform
    out = []
    robot, camera, scene = make_twin(seed=0, n_parcels=5, time_scale=40.0)
    rpy, xyz, _ = load_cam_calib(CAM_RPY_DEFAULT, TOOL_COORDS[CAM_TOOL][:3])
    try:
        cell = Cell(robot, CAM_TOOL, SUCTION_TOOL, 0.0, rpy, cam_xyz=xyz)
        out.append(("Cell(twin) constructs, Euler convention check passes", True, ""))
    except RuntimeError as exc:
        return [("Cell(twin) constructs", False, str(exc))]
    err = np.linalg.norm(np.subtract(robot.GetActualToolFlangePose()[1][:3], HOME_POSE[:3]))
    out.append(("starts at HOME_POSE", err < 0.5 and len(home_joints(robot)) == 6, f"{err:.2f} mm"))
    # camera: depth at home puts the bin plane where bin.json says and the parcels on top of it
    bgr, depth, _ = camera.read()
    pts = transform(camera.T_base_cam(), depth_to_points(depth * 1000.0, camera.K)).reshape(-1, 3)
    uvh = scene.to_plane(pts[np.isfinite(pts).all(axis=1)])
    inside = uvh[scene.inside_bin(uvh[:, :2])]
    floor, top = np.median(inside[np.abs(inside[:, 2]) < 8, 2]), inside[:, 2].max()
    tallest = max(p.size[2] for p in scene.parcels())
    out.append(("depth: bin plane at the saved height, parcels on it",
                abs(floor) < 3 and abs(top - tallest) < 8, f"plane {floor:+.1f} mm, top {top:.0f} vs {tallest:.0f} mm"))
    out.append(("colour image", bgr.shape == (480, 640, 3) and bgr.std() > 5, f"std {bgr.std():.0f}"))
    # pick the first parcel straight: hover, MoveL down with DO0 on, lift, home, release
    parcel = scene.parcels()[0]
    centre, n = top_of(parcel)
    R = np.column_stack([parcel.T[:3, 0], -parcel.T[:3, 1], -n])        # tool Z into the parcel
    T = np.eye(4)
    T[:3, :3] = R
    try:
        for label, lift, vel, kind in (("hover", 120.0, 70, "ptp"), ("grasp", -3.0, 10, "lin"), ("lift", 150.0, 20, "lin")):
            T[:3, 3] = centre + n * lift
            (cell.move_ptp if kind == "ptp" else cell.move)(T_to_pose(T), vel, label)
            if label == "hover":
                robot.SetDO(0, 1)
        held = scene.is_held() and scene.parcels_in_bin() == 4
        home_pos(robot, vel=70)
        robot.SetDO(0, 0)
        robot.SetDO(1, 1)
        out.append(("pick, carry home, release -> delivered", held and scene.delivered() == 1,
                    f"held {held}, delivered {scene.delivered()}"))
    except RuntimeError as exc:
        out.append(("pick, carry home, release -> delivered", False, str(exc)))
    # stop from another thread
    robot.teleport(HOME_SEED)
    robot.time_scale = 1.0
    threading.Timer(0.3, robot.stop_motion).start()
    t0 = time.monotonic()
    err = robot.MoveJ([60.0, -100.0, -60.0, -130.0, 80.0, 40.0], 0, 0, vel=20)
    took = time.monotonic() - t0
    out.append(("StopMotion from another thread ends MoveJ", err == 0 and 0.25 < took < 0.45
                and robot.robot_state_pkg.motion_done == 1, f"returned after {took:.2f} s"))
    robot.inject_fault(1, 33)
    refused = robot.MoveJ(HOME_SEED, 0, 0, vel=20)
    robot.ResetAllError()
    out.append(("fault refuses motion until ResetAllError", refused != 0 and robot.robot_state_pkg.main_code == 0,
                f"error {refused}"))
    out.append(("joint limit -> error code", robot.MoveJ([0, 0, 0, 0, 0, 200], 0, 0) == ERR_LIMIT, ""))
    return out


def main():
    results = _selfcheck()
    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}: {name}{'  (' + detail + ')' if detail else ''}")
    return 0 if all(ok for _, ok, _ in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
