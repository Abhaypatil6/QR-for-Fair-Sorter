"""Suction pick on the Fairino cobot with the wrist Gemini 2 (camera = tool 5, suction = tool 1).

ONE parcel per run. Sequence: go to HOME first (skip: --no_start_home) -> measure there
-> plan in the robot BASE frame -> pre-grasp along the surface normal -> slow approach (small
press for the seal) -> vacuum on -> wait (optionally check a vacuum-sensor input) -> lift
straight up -> optional place + vacuum off -> RETURN TO HOME (HOME_POSE in home_pos.py).
Dry run (no --execute) moves nothing: it plans, checks IK for every pose and prints them.
"""

from __future__ import annotations

import contextlib
import time

import numpy as np
import rich
from cube_pick.config import clear_faults, connect_robot, ensure_automatic
from cube_pick.robot.home_pos import HOME_POSE, home_joints, home_pos
from cube_pick.robot.pick_cube import (CAM_RPY_DEFAULT, VEL_DESCEND, VEL_LIFT, VEL_TRAVEL,
                                       Cell, T_to_pose, call, pose_to_T)

from suction_pick.vision.geometry import depth_to_points, transform
from suction_pick.robot.fence import Fence, FenceStop


def tool_pose(position, R_tool):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R_tool, position
    return T_to_pose(T)


def approach_distance(grasp, args):
    """How far above the parcel (along its normal) the hover point must be: at least
    approach_mm, and `clearance_mm` above the highest thing near the path (e.g. a bin rim), so the
    joint move ends ABOVE the bin and only the straight, collision-checked line goes into it."""
    return max(args.approach_mm, grasp.terms.get("clear_height_mm", 0.0) + args.clearance_mm)


def waypoints(grasp, args):
    """pre-grasp (hover), grasp (pressed), lift poses for one grasp, in the base frame (mm, deg).
    Approach and lift run along the same line (the surface normal), the one checked for collisions."""
    z = grasp.R[:, 2]  # approach normal, out of the surface
    R_tool = grasp.R_tool
    d = approach_distance(grasp, args)
    return {
        "pre-grasp": tool_pose(grasp.tcp + d * z, R_tool),
        "grasp": tool_pose(grasp.tcp - args.press_mm * z, R_tool),
        "lift": tool_pose(grasp.tcp + max(args.lift_mm, d) * z, R_tool),
    }


class Vacuum:
    """Suction output(s) plus an optional release output (e.g. blow-off valve), pulsed on release."""

    def __init__(self, robot, outputs, tool_io, n_cups, release=None, release_time=2.0, sleep=None, keep_on=False, release_delay=0.3):
        if len(outputs) not in (1, n_cups):
            raise ValueError(f"--vacuum_do needs 1 output (shared) or {n_cups} (one per cup).")
        self.robot, self.outputs, self.tool_io = robot, outputs, tool_io
        self.release_port, self.release_time = release, release_time
        # keep_on: the suction output (pump) stays ON between cycles so the pressure is already there at the next
        # grasp; a release then only pulses the blow-off output. Only possible WITH a release output - without
        # one the suction must go off to let go of the parcel.
        self.keep_on = bool(keep_on) and release is not None
        self.release_delay = max(0.0, float(release_delay))   # DO(suction) OFF first, THEN DO(release) ON
        self._sleep = sleep or time.sleep      # the loop passes an interruptible sleep (emergency stop)

    def _set(self, port, on):
        fn = self.robot.SetToolDO if self.tool_io else self.robot.SetDO
        call(f"{'SetToolDO' if self.tool_io else 'SetDO'}({port}, {int(on)})", fn(port, int(on), 0, 0))

    def release_off(self):
        if self.release_port is not None:
            self._set(self.release_port, False)

    def release(self):
        """Suction (DO0) OFF first, after --release_delay the release output (DO1) ON for release_time, then DO1
        OFF: the suction is closed again and the pump can build pressure for the next parcel."""
        if not self.keep_on:
            for port in self.outputs:
                self._set(port, False)
            print(f"[VACUUM] suction OFF (outputs {self.outputs})")
        if self.release_port is None:
            return
        if not self.keep_on and self.release_delay:
            self._sleep(self.release_delay)        # suction is fully OFF before the blow-off starts
        self._set(self.release_port, True)
        print(f"[VACUUM] release ON (DO{self.release_port}) for {self.release_time:g} s")
        try:
            self._sleep(self.release_time)
        finally:                                   # the blow-off valve is ALWAYS switched off again
            self._set(self.release_port, False)
            print(f"[VACUUM] release OFF (DO{self.release_port})")

    def force_off(self):
        """Suction output(s) OFF no matter what keep_on says (end of the run)."""
        for port in self.outputs:
            self._set(port, False)
        print(f"[VACUUM] suction OFF (outputs {self.outputs})")

    def set(self, on, active=None):
        if not on and self.keep_on:
            print("[VACUUM] suction stays ON (keep_suction)")
            return
        ports = (self.outputs if len(self.outputs) == 1 or active is None
                 else [o for o, a in zip(self.outputs, active) if a])
        for port in ports:
            fn = self.robot.SetToolDO if self.tool_io else self.robot.SetDO
            call(f"{'SetToolDO' if self.tool_io else 'SetDO'}({port}, {int(on)})", fn(port, int(on), 0, 0))
        print(f"[VACUUM] {'ON' if on else 'OFF'} (outputs {ports}{', tool IO' if self.tool_io else ''})")


def measure_and_plan(cell, args, plan_fn, camera=None):
    """Capture at the current pose and plan in the base frame.

    camera: a CameraSession (or open raw camera) to capture with and leave open; None = open the
    camera for this one image and close it again.
    """
    from suction_pick.vision.camera import capture
    cell.wait_still()
    T_base_cam = cell.flange() @ cell.T_flange_optical  # mm, valid while the arm is still
    bgr, depth, K = capture(args.frames) if camera is None else capture(args.frames, camera=camera)
    points = transform(T_base_cam, depth_to_points(depth, K))
    return plan_fn(bgr, depth, K, points, T_base_cam)


def equivalent_grasps(g):
    """The grasp, plus the same grasp turned 180 deg about the approach axis if the cup layout
    is symmetric (e.g. 2 identical cups): same cups on the same spots, different wrist angle."""
    from suction_pick.planning.planner import Grasp
    if not g.terms.get("turned_clear", True):           # turned version would hit something
        return [g]
    local = (g.cups - g.tcp) @ g.R                       # cup offsets in the gripper frame
    perm = []
    for c in local:
        d = np.linalg.norm(local[:, :2] + c[:2], axis=1)  # where -c lies
        if d.min() > 1.0:
            return [g]
        perm.append(int(np.argmin(d)))
    R2 = g.R @ np.diag([-1.0, -1.0, 1.0])
    turned = Grasp(g.tcp, R2, g.tcp + local @ R2.T, g.active[perm], g.cup_labels[perm],
                   g.n_objects, g.score, dict(g.terms))
    return [g, turned]


_SOLVE = object()   # linear_chain_problem(q_first=...): "solve the first pose yourself"


def linear_chain_problem(cell, poses, names, max_step_deg=30.0, j5_min_deg=5.0, q_first=_SOLVE):
    """Check that straight-line (MoveL) moves through `poses` stay in ONE joint configuration.

    The first pose is reached by a PTP move, so it may use any configuration; each next pose
    is solved close to the previous solution. A large joint jump or a wrist (J5) near 0 deg
    means the controller would stop the MoveL with fault 1/33/34 (configuration change /
    singular pose). Returns a description of the problem, or None.
    q_first: the IK solution of poses[0] (cell.reachable(poses[0]); None = known unreachable) if the
    caller already has it, which saves one round trip to the controller.
    """
    ref = None
    for pose, name in zip(poses, names):
        q = q_first if (ref is None and q_first is not _SOLVE) else cell.reachable(pose, ref)
        if q is None:
            return f"{name} is unreachable"
        if abs(q[4]) < j5_min_deg:
            return f"{name} is at a wrist singularity (J5 = {q[4]:.1f} deg)"
        if ref is not None:
            step = float(np.max(np.abs(np.subtract(q, ref))))
            if step > max_step_deg:
                return f"straight move to {name} needs a {step:.0f} deg joint change (configuration flip)"
        ref = q
    return None


def make_arm_walls(robot, args):
    """Cubicle walls for the whole-arm check, or None (no bin / --no_bin / --no_arm_check / wrong model)."""
    if args.no_bin or args.no_arm_check:
        return None
    from suction_pick.robot import arm
    from suction_pick.robot import workcell
    bin_ = workcell.for_args(args)
    if bin_ is None:
        return None
    err = arm.model_error(robot)
    if err > 1.0:
        print(f"[ARM] WARNING: arm model is {err:.1f} mm off the controller (not an FR10?): whole-arm check OFF")
        return None
    return workcell.arm_wall_points(bin_, args.bin_height)


def plan_route(cell, wps, q_start, q_home, walls, args):
    """Check the whole arm along home -> pre-grasp -> grasp -> lift -> home against the cubicle.
    If too close, retry with a via point straight above the pre-grasp, above the walls.
    Returns (waypoints, report) or (None, reason)."""
    if walls is None:
        return wps, ["whole-arm check off (no bin.json, --no_bin or --no_arm_check)"]
    from suction_pick.robot import arm

    def check(w):
        lines, worst = [], np.inf
        q_pre = cell.reachable(w["pre-grasp"])
        if q_pre is None:
            return -np.inf, ["pre-grasp unreachable"]
        moves = []
        if "via" in w:
            q_via = cell.reachable(w["via"])
            if q_via is None:
                return -np.inf, ["via point unreachable"]
            moves.append(("home -> via (joint move)", arm.joint_path(q_start, q_via)))
            moves.append(("via -> pre-grasp", arm.linear_path(cell, w["via"], w["pre-grasp"], q_via)))
        else:
            moves.append(("home -> pre-grasp (joint move)", arm.joint_path(q_start, q_pre)))
        down = arm.linear_path(cell, w["pre-grasp"], w["grasp"], q_pre)
        moves.append(("pre-grasp -> grasp", down))
        up = arm.linear_path(cell, w["grasp"], w["lift"], down[-1]) if down else None
        moves.append(("grasp -> lift", up))
        last = up[-1] if up else None
        if "via" in w and last is not None:
            back = arm.linear_path(cell, w["lift"], w["via"], last)
            moves.append(("lift -> via", back))
            last = back[-1] if back else None
        if last is not None:
            moves.append(("-> home (joint move)", arm.joint_path(last, q_home)))
        for name, qs in moves:
            if qs is None:
                return -np.inf, [f"{name}: no IK solution along the line"]
            d, link, _ = arm.path_clearance(qs, walls)
            worst = min(worst, d)
            lines.append(f"{name}: {d:.0f} mm ({link})")
        return worst, lines

    d, lines = check(wps)
    if d >= args.arm_margin:
        return wps, lines
    via = list(wps["pre-grasp"])
    via[2] = max(via[2], float(walls[:, 2].max()) + args.via_clearance)
    wps2 = {"via": via, **wps}
    d2, lines2 = check(wps2)
    if d2 >= args.arm_margin:
        return wps2, ["direct route too close (" + "; ".join(lines) + ") -> via point above the walls"] + lines2
    return None, [f"arm would come {max(d, d2):.0f} mm from the cubicle (limit {args.arm_margin:g}): "
                  + "; ".join(lines2 if d2 > d else lines)]


def make_fence(robot, cell, args):
    """Live wall monitor for the virtual bin, or None (no bin.json / --no_bin)."""
    if args.no_bin:
        print("[FENCE] off (--no_bin)")
        return None
    from cube_pick.config import ROBOT_IP
    from suction_pick.robot import workcell
    from suction_pick.app.cli import build_config
    from suction_pick.planning.planner import ee_model
    bin_ = workcell.for_args(args)
    if bin_ is None:
        print("[FENCE] off: no bin.json (measure the board with:  python run.py bin)")
        return None
    gripper, _, params = build_config(args)
    walls = workcell.wall_points(bin_, args.bin_height)
    print(f"[FENCE] live wall monitor ON: walls {args.bin_height:g} mm, stops the robot within "
          f"{args.fence_margin:g} mm of a wall")
    return Fence(robot, ROBOT_IP, walls, ee_model(gripper, params.hover_radius), params.collision_tol,
                 cell.T_flange_gripper, margin=args.fence_margin, arm_walls=make_arm_walls(robot, args))


def go_home(cell, robot, vel, settle=None):
    print(f"[MOVE] home: {np.round(HOME_POSE, 1).tolist()} (flange, vel {vel})")
    home_pos(robot, vel=vel)
    cell.wait_still(settle)


def choose_route(cell, grasps, args, q_now, q_home, arm_walls, say=print):
    """First grasp (best score first) that has a safe, reachable route: (index, grasp, waypoints,
    arm_report), or None. Each grasp is tried as is and, for a symmetric cup layout, turned 180 deg
    about the approach axis; of the usable ones the least wrist / arm motion from `q_now` wins.
    Shared by `pick` and `pick_qr` (and the continuous loop). Prints through `say`."""
    now = np.asarray(q_now, float)
    for i, grasp in enumerate(grasps):
        options = []  # (largest joint change from now, grasp, waypoints, report)
        for g in equivalent_grasps(grasp):
            wps = waypoints(g, args)
            q_pre = cell.reachable(wps["pre-grasp"])  # solved once: chain check + joint change
            problem = linear_chain_problem(cell, [wps["pre-grasp"], wps["grasp"], wps["lift"]],
                                           ["pre-grasp", "grasp", "lift"], q_first=q_pre)
            if problem:
                say(f"[IK] grasp #{i + 1}: {problem}")
                continue
            route, report = plan_route(cell, wps, now, q_home, arm_walls, args)
            if route is None:
                say(f"[ARM] grasp #{i + 1}{' (turned 180)' if g is not grasp else ''}: {report[0]}")
                continue
            options.append((float(np.max(np.abs(np.subtract(q_pre, now)))), g, route, report))
        if not options:
            say(f"[IK] grasp #{i + 1}: not usable; trying the next one")
            continue
        change, g, wps, arm_report = min(options, key=lambda o: o[0])  # least wrist/arm motion
        say(f"[IK] grasp #{i + 1}: largest joint change to pre-grasp {change:.0f} deg"
            f"{' (cups turned 180 deg: same grasp, less wrist motion)' if g is not grasp else ''}")
        say("[ARM] whole-arm distance to the cubicle per move: " + " | ".join(arm_report))
        return i, g, wps, arm_report
    return None


def startup(args):
    """Connect, clear a controller fault (asks), switch to automatic (--execute), load the camera
    calibration, build the Cell, check that HOME has an IK solution, start the live fence.
    Returns (robot, cell, fence). SystemExit('[ABORT] ...') if the robot cannot be used."""
    robot = connect_robot()
    st = robot.robot_state_pkg
    try:
        clear_faults(robot, ask=True)
    except RuntimeError as exc:
        raise SystemExit(f"[ABORT] {exc}")
    if args.execute:
        try:
            ensure_automatic(robot)   # SDK motion needs automatic mode
        except RuntimeError as exc:
            raise SystemExit(f"[ABORT] {exc}")
    else:
        print(f"[ROBOT] Mode: {'automatic' if st.robot_mode == 0 else 'manual'} "
              "(dry run: left as it is; --execute switches to automatic)")
    from cube_pick.config import TOOL_COORDS
    from suction_pick.robot.calibrate import load_cam_calib
    cam_rpy, cam_xyz, source = load_cam_calib(CAM_RPY_DEFAULT, TOOL_COORDS[args.cam_tool][:3])
    print(f"[CAM] camera calibration from {source}: rpy {np.round(cam_rpy, 2).tolist()}, "
          f"xyz {np.round(cam_xyz, 1).tolist()}")
    cell = Cell(robot, args.cam_tool, args.suction_tool, args.cam_yaw,
                None if args.use_tool_rotation else cam_rpy, cam_xyz=cam_xyz)
    home_joints(robot)  # raises if the home pose has no IK solution
    fence = make_fence(robot, cell, args)
    return robot, cell, fence


class Motor:
    """The suction motor (pump) on its own digital output: ON for the whole run, OFF only when the run ends."""

    def __init__(self, robot, port, tool_io=False):
        self.robot, self.port, self.tool_io = robot, int(port), tool_io
        self.enabled = self.port >= 0

    def _set(self, on):
        fn = self.robot.SetToolDO if self.tool_io else self.robot.SetDO
        call(f"{'SetToolDO' if self.tool_io else 'SetDO'}({self.port}, {int(on)})", fn(self.port, int(on), 0, 0))

    def on(self):
        if self.enabled:
            self._set(True)                       # idempotent: safe to repeat at the start of every cycle

    def off(self):
        if self.enabled:
            self._set(False)
            print(f"[MOTOR] suction motor OFF (DO{self.port})")


def descend_with_suction(mv, vacuum, wps, grasp, args, check=lambda: None):
    """Hover -> straight down to `--suction_start_mm` above the grasp point (fast) -> suction ON -> the last
    stretch down to the grasp (slow, cups seal). The suction used to start at the hover point, which can be
    300+ mm above the parcel (the bin walls set the hover height): it ran for the whole descent. Same straight
    line as the planned, collision-checked approach, only split in two."""
    start_mm = float(getattr(args, "suction_start_mm", 30.0))
    hover_to_grasp = float(np.linalg.norm(np.subtract(wps["pre-grasp"][:3], wps["grasp"][:3])))
    if 0 < start_mm < hover_to_grasp - 5.0:
        near = tool_pose(grasp.tcp + start_mm * grasp.R[:, 2], grasp.R_tool)
        mv("lin", near, VEL_TRAVEL, f"{start_mm:g} mm above the parcel (suction starts here)")
    check()
    vacuum.set(True, grasp.active)
    mv("lin", wps["grasp"], VEL_DESCEND, "grasp", settle=None)    # keeps the settle: cups seal meanwhile


MAX_VEL = 60.0     # no move is ever faster than this (% of the controller's maximum), whatever --speed_factor says


def scaled_vel(vel, args):
    """vel (%) x --speed_factor, capped at MAX_VEL. ONE place that makes every movement faster / slower."""
    return float(min(float(vel) * float(getattr(args, "speed_factor", 1.0)), MAX_VEL))


def make_movers(cell, robot, fence, args):
    """(watch, mv, home): the move wrappers of one pick, watched by the live virtual-wall monitor (if any).

    SETTLE POLICY. Cell waits SETTLE_S (0.6 s) after every move, but that is only needed so the camera
    sees still frames and the cups can seal; MoveL / MoveJ already block until the move is finished. So
    mv() / home() do NOT settle by default. Pass settle=None (= the Cell default) where it matters: the
    move that ends at HOME before the measuring capture, the descent to the grasp (its settle is also
    vacuum build-up time on top of --vacuum_wait), and before every QR scan (raise_for_scan, move_joint).
    """
    def watch(label):
        return fence.watch(label) if fence else contextlib.nullcontext()

    def mv(kind, pose, vel, label, settle=0.0):
        with watch(label):
            (cell.move_ptp if kind == "ptp" else cell.move)(pose, scaled_vel(vel, args), label, settle=settle)

    def home(label, settle=0.0):
        with watch(label):
            go_home(cell, robot, scaled_vel(args.home_vel, args), settle=settle)
    return watch, mv, home


def start_at_home(args, robot, home):
    """--start_home (default): measure from the same HOME pose every time. Returns None to carry on,
    or the exit code for run(): 0 = cancelled by the user, 1 = stopped at a virtual wall, 130 = Ctrl+C."""
    if not args.start_home:
        return None
    flange = call("GetActualToolFlangePose", robot.GetActualToolFlangePose())
    dist = float(np.linalg.norm(np.subtract(flange[:3], HOME_POSE[:3])))
    if dist < 1.0:
        print("[HOME] Already at the home pose.")
    elif not args.execute:
        print(f"[DRY RUN] Robot is {dist:.0f} mm from home; --execute would move home first. "
              "Measuring here instead.")
    elif input(f"Robot is {dist:.0f} mm from home. Type 'y' to move home ({args.home_vel:g}% speed) "
               "and start: ").strip().lower() == "y":
        try:
            home("home (start)", settle=None)   # the measuring capture follows: keep the settle
        except FenceStop as exc:
            print(f"[FENCE] STOPPED: {exc}. Jog the robot clear on the pendant.")
            return 1
        except KeyboardInterrupt:
            robot.StopMotion()
            print("\n[STOP] Ctrl+C -> StopMotion")
            return 130
    else:
        print("Cancelled.")
        return 0
    return None


def run(args, plan_fn):
    robot, cell, fence = startup(args)
    _, mv, home = make_movers(cell, robot, fence, args)
    code = start_at_home(args, robot, home)
    if code is not None:
        return code
    grasps = measure_and_plan(cell, args, plan_fn)
    if not grasps:
        print("[PLAN] No grasp found.")
        return 1

    now = np.array(call("GetActualJointPosDegree", robot.GetActualJointPosDegree()))
    route = choose_route(cell, grasps, args, now, home_joints(robot), make_arm_walls(robot, args))
    if route is None:
        print("[PLAN] None of the grasps is reachable from here.")
        return 1
    i, g, wps, _ = route
    print(f"[CLEAR] highest obstacle near the path {g.terms.get('clear_height_mm', 0):.0f} mm above the parcel "
          f"-> hover / lift {approach_distance(g, args):.0f} mm above it (end effector checked against walls)")
    print(f"[PICK] grasp #{i + 1}: {g.n_objects} object(s), cups active {g.active.astype(int).tolist()}, "
          f"tilt {g.tilt_deg:.1f} deg")
    for name, pose in wps.items():
        print(f"   {name:9s} {np.round(pose, 1).tolist()}")
    place = None
    if args.place:
        place = {"place-above": list(args.place[:2]) + [args.place[2] + args.approach_mm] + list(args.place[3:]),
                 "place": list(args.place)}
        problem = linear_chain_problem(cell, [place["place-above"], place["place"]], ["place-above", "place"])
        if problem:
            raise SystemExit(f"[ABORT] place: {problem}")
        for name, pose in place.items():
            print(f"   {name:9s} {np.round(pose, 1).tolist()}")
    print(f"   {'home':9s} {np.round(HOME_POSE, 1).tolist()} (flange)"
          f"{'' if args.home else '  - skipped (--no_home)'}")
    if fence:
        planned = {name: fence.clearance(T_to_pose(pose_to_T(pose) @ np.linalg.inv(cell.T_flange_gripper)))
                   for name, pose in wps.items()}
        print("[FENCE] planned distance to the virtual walls: " +
              ", ".join(f"{k} {d:.0f} mm ({part})" for k, (d, part, _) in planned.items()))
    if not args.execute:
        print("[DRY RUN] Nothing moved. Add --execute (with --vacuum_do) to pick.")
        return 0

    vacuum = Vacuum(robot, args.vacuum_do, args.tool_io, len(g.active),
                    None if args.release_do < 0 else args.release_do, args.release_time,
                    release_delay=getattr(args, "release_delay", 0.3))
    if input("Type 'y' to pick: ").strip().lower() != "y":
        print("Cancelled.")
        return 0
    try:
        vacuum.set(False)                                             # start: suction and release off
        vacuum.release_off()
        if "via" in wps:                                              # up and over the walls
            mv("ptp", wps["via"], VEL_TRAVEL, "via (above the walls)")
            mv("lin", wps["pre-grasp"], VEL_TRAVEL, "pre-grasp (hover)")
        else:
            mv("ptp", wps["pre-grasp"], VEL_TRAVEL, "pre-grasp (hover)")  # free-space travel
        descend_with_suction(mv, vacuum, wps, g, args)                # suction ON only close to the parcel
        time.sleep(args.vacuum_wait)
        if args.vacuum_di is not None:
            ok = call("GetDI", robot.GetDI(args.vacuum_di, 0))
            if ok != 1:
                print("[VACUUM] No vacuum confirmed by the sensor input: releasing and backing off.")
                vacuum.release()
                mv("lin", wps["pre-grasp"], VEL_LIFT, "back off")
                if "via" in wps:
                    mv("lin", wps["via"], VEL_LIFT, "up to via (above the walls)")
                if args.home:
                    home("home")
                return 1
        mv("lin", wps["lift"], VEL_LIFT, "lift")
        if "via" in wps:
            mv("lin", wps["via"], VEL_LIFT, "up to via (above the walls)")
        if place:
            mv("ptp", place["place-above"], VEL_TRAVEL, "place-above")
            mv("lin", place["place"], VEL_DESCEND, "place")
            vacuum.release()                                          # suction off + release pulse
            mv("lin", place["place-above"], VEL_LIFT, "retreat")
            print("[PICK] Placed.")
            if args.home:
                home("home")
        elif args.home:
            home("home")  

            for i in range(int(min(getattr(args, "home_wait", 5), 5))):      # hold time = --home_wait (default 5 s)
                rich.print(f"[green]detection of the parcel [/green] : {i}")
                time.sleep(1)
                        # carry the parcel home
            vacuum.release()                                          # suction off + release pulse at home
            print("[PICK] Released the parcel at the home pose.")
            

        else:
            print("[PICK] Holding the parcel (suction ON): --no_home and no --place given.")
        print("[PICK] Done: one parcel. Run again for the next one.")
        return 0
    except FenceStop as exc:
        print(f"[FENCE] STOPPED: {exc}. Suction left as it was (a held parcel is not dropped). "
              "Jog the robot clear on the pendant.")
        return 1
    except KeyboardInterrupt:
        robot.StopMotion()
        print("\n[STOP] Ctrl+C -> StopMotion. Vacuum left as it was (switching it off would drop "
              "a held object).")
        return 130
