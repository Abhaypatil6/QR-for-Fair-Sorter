"""Suction pick WITH QR check. New file: robot/pick.py is untouched and only imported from.

Same pick as robot/pick.py (home -> measure -> plan -> pre-grasp -> suction -> grasp -> lift), then:

  (No QR code is read BEFORE the pick: only the parcel in the gripper counts.)
  1. go --qr_raise_mm (100) further straight up, then swing (joint move) to the taught QR SCAN POSITION
     (settings/devices.py: QR_SCAN_JOINTS), clear of the side-mounted QR camera; look for a QR code there
  2. found           -> keep the pose: J6 is NOT rotated, J5 is NOT tilted
  3. not found       -> rotate J6 by --qr_j6_deg, look again
  3b. not found      -> turn J6 --qr_j6_more_deg (30) further in the same direction, look again
  4. still not found -> tilt J5 by --qr_j5_deg (90), look again
  5. return to the HOME pose (box released there, like robot/pick.py)

Start with:  python run_qr.py --execute      (all other `pick` options work as usual)
"""

from __future__ import annotations

import time

import numpy as np
from cube_pick.robot.home_pos import HOME_POSE, home_joints
from cube_pick.robot.pick_cube import VEL_LIFT, VEL_TRAVEL, call

from suction_pick.robot.fence import FenceStop
from suction_pick.robot.pick import (Motor, Vacuum, descend_with_suction, scaled_vel, approach_distance, choose_route, make_arm_walls, make_movers,
                                     measure_and_plan, start_at_home, startup)

J5_LIMIT, J6_LIMIT = 170.0, 355.0   # keep clear of the Fairino joint limits (deg)


def turn_target(current, delta, limit):
    """current + delta, or current - delta if that would leave the joint limit. None if neither fits."""
    for d in (delta, -delta):
        if abs(current + d) <= limit:
            return current + d
    return None


def qr_sequence(scan, rotate_j6, tilt_j5, say=print, rotate_j6_more=None):
    """The decision logic, independent of the robot (so it can be tested without one).

    scan(label) -> list of decoded strings; rotate_j6() / tilt_j5() move the joint; rotate_j6_more() (optional)
    turns J6 a bit further in the same direction when the first J6 turn found nothing, before the tilt.
    Returns (decoded strings, stage) with stage in 'lift', 'j6', 'j6 more', 'j5', or None if never seen.
    """
    found = scan("after lift")
    if found:
        say(f"[QR] detected after the lift: {found} -> J6 not rotated, J5 not tilted")
        return found, "lift"
    say("[QR] not detected -> rotating J6")
    rotate_j6()
    found = scan("after J6")
    if found:
        say(f"[QR] detected after rotating J6: {found} -> J5 not tilted")
        return found, "j6"
    if rotate_j6_more is not None:
        say("[QR] not detected after the J6 turn -> turning J6 further")
        if rotate_j6_more():                        # False/None = the further turn was not possible
            found = scan("after J6 more")
            if found:
                say(f"[QR] detected after the further J6 turn: {found} -> J5 not tilted")
                return found, "j6 more"
    say("[QR] still not detected -> tilting J5")
    tilt_j5()
    found = scan("after J5")
    if found:
        say(f"[QR] detected after tilting J5: {found}")
        return found, "j5"
    say("[QR] NOT detected after J6 rotation and J5 tilt")
    return [], None


# (level_tol deg, min_height mm, max_table_tilt deg): strict first, looser only if nothing was found
ADAPT_LADDER = [(None, None, None), (8.0, 5.0, 6.0), (10.0, 4.0, 8.0)]


class LazyQRCamera:
    """The QR webcam (vision/qr_camera.QRCamera, /dev/video2 by default), opened on the first read and
    stopped by close(). QR codes are NEVER read from the Orbbec colour image. Used as the `camera` of a
    QRScanner, which does not close a camera it was handed: the owner (run_qr / the loop) calls close()."""

    def __init__(self, index=None, factory=None):
        from suction_pick.settings.devices import QR_CAMERA_INDEX
        index = QR_CAMERA_INDEX if index is None else index
        self.index, self._factory, self._cam = int(index), factory, None

    def read(self):
        if self._cam is None:
            if self._factory is not None:
                self._cam = self._factory(self.index)
            else:
                from suction_pick.vision.qr_camera import QRCamera
                self._cam = QRCamera(self.index)
        return self._cam.read()

    def stop(self):
        self.close()

    def close(self):
        cam, self._cam = self._cam, None
        if cam is not None:
            cam.stop()


def make_qr_camera(args):
    """The QR camera of one run, from --qr_camera (a single place to replace in tests / the twin)."""
    return LazyQRCamera(getattr(args, "qr_camera", None))


HOME_QR_TIMEOUT_S = 2.0   # looking for a code in the home view: short, the parcel is usually not facing it


def read_home_qr(camera, say=print) -> list[str]:
    """QR strings visible to the QR camera right now ([] if none or the webcam cannot be used). A few
    frames are read first so the webcam exposure settles. Never raises for a missing webcam: the
    lift / J6 / J5 search later still reports it."""
    from suction_pick.vision.qr import QRScanner
    try:
        return QRScanner(camera=camera).scan("home image", HOME_QR_TIMEOUT_S, warmup=3)
    except RuntimeError as exc:
        say(f"[QR] QR camera not usable at home: {exc}")
        return []


def adaptive_plan(plan_fn, args, state, say=print, restore=False, qr_reader=None):
    """Wrap plan_fn: read the QR code in the home view, and if no grasp comes out (table or boxes
    changed, tilt check aborts, flat parcel not 'level'), retry the SAME capture with looser
    --level_tol / --min_height / --max_table_tilt. The original values are tried first.
    Never loosens beyond table tilt 8 deg: above that the calibration really is wrong -> recalibrate.
    restore=True puts the three values back after every call (the continuous loop reuses `args`, so a
    relaxed cycle must not leave the next cycle relaxed); the one-shot run keeps them (default).
    qr_reader: () -> list[str], the "QR already readable at home" check. It reads the QR WEBCAM (not the
    Orbbec colour image, which is only used for planning); default: a short-lived QRCamera(args.qr_camera)."""
    base = (args.level_tol, args.min_height, args.max_table_tilt)

    def plan_relaxing(bgr, depth, K, points, T_base_cam):
        state["qr"] = []                 # QR codes are read ONLY after the pick, never before (qr_reader is ignored)
        last = "no grasp found"
        for n, (lt, mh, mt) in enumerate(ADAPT_LADDER):
            args.level_tol = base[0] if lt is None else max(base[0], lt)
            args.min_height = base[1] if mh is None else min(base[1], mh)
            args.max_table_tilt = base[2] if mt is None else max(base[2], mt)
            if n:
                say(f"[ADAPT] nothing usable ({last}) -> retry {n}: level_tol {args.level_tol:g}, "
                    f"min_height {args.min_height:g}, max_table_tilt {args.max_table_tilt:g}")
            try:
                grasps = plan_fn(bgr, depth, K, points, T_base_cam)
            except SystemExit as exc:                      # the table-tilt abort of cmd_pick
                last = str(exc.code or exc)[:90]
                if "table differs" not in str(exc.code):
                    raise
                continue
            if grasps:
                if n:
                    say(f"[ADAPT] grasp found with relaxed checks (step {n}): check the printed pick "
                        "before typing 'y'. If the table / boxes moved for good: python run.py bin")
                return grasps
            last = "no graspable surface"
        say("[ADAPT] still nothing. Camera calibration or the bin no longer matches this setup: run "
            "`python run.py calibrate`, then `python run.py bin`.")
        return []

    def wrapped(bgr, depth, K, points, T_base_cam):
        try:
            return plan_relaxing(bgr, depth, K, points, T_base_cam)
        finally:
            if restore:
                args.level_tol, args.min_height, args.max_table_tilt = base
    return wrapped


def joint_move(robot, joints, fallback_tool, vel, label="MoveJ"):
    """Joint move to `joints` given ONLY as joint angles. The SDK then fills in the Cartesian target with the
    controller's forward kinematics, which uses the tool that is ACTIVE on the controller (the tool of the last
    motion). Commanding a different tool makes the joint and Cartesian targets disagree and the controller refuses
    the move (error 154, seen right after the move home, which runs with tool 0). So the move names the active tool:
    for a joint move the path is the same whichever tool is named."""
    err, tool = robot.GetActualTCPNum()
    if err != 0:
        tool = fallback_tool
    call(label, robot.MoveJ(list(joints), int(tool), 0, vel=vel))


def move_joint(robot, cell, index, delta_deg, limit, tool, vel, watch, both_ways=True):
    """Joint move of ONE joint (index 0-5) by the FULL delta_deg. Tries +delta first, then -delta: the second
    is used when the first is outside our limit OR the controller refuses it (its real limit may be tighter
    than `limit`). both_ways=False: only +delta (e.g. continuing a turn in the same direction). Never a partial
    turn. Prints and returns the rotation that was actually achieved (deg, signed; 0.0 if skipped)."""
    q = list(call("GetActualJointPosDegree", robot.GetActualJointPosDegree()))
    deltas = (delta_deg, -delta_deg) if both_ways else (delta_deg,)
    candidates = [q[index] + d for d in deltas if abs(q[index] + d) <= limit]
    if not candidates:
        print(f"[QR] J{index + 1} cannot turn {delta_deg:+g} deg from {q[index]:.1f} (limit {limit:g}): skipped")
        return 0.0
    last_error = None
    for target in candidates:
        new = list(q)
        new[index] = target
        print(f"[QR] J{index + 1}: {q[index]:.1f} -> {target:.1f} deg (turn {target - q[index]:+.0f} deg)")
        try:
            with watch(f"J{index + 1} {target - q[index]:+g} deg"):
                joint_move(robot, new, tool, vel)
                cell.wait_still()
        except RuntimeError as exc:                       # controller refused (e.g. its own joint limit): other way
            last_error = exc
            print(f"[QR] J{index + 1} move to {target:.1f} deg refused ({exc})" +
                  ("; trying the other direction" if target != candidates[-1] else ""))
            continue
        done = list(call("GetActualJointPosDegree", robot.GetActualJointPosDegree()))[index]
        print(f"[QR] J{index + 1} turned {done - q[index]:+.1f} deg (asked {target - q[index]:+.0f})")
        if abs(done - target) > 3.0:
            print(f"[QR] WARNING: J{index + 1} stopped {abs(done - target):.1f} deg short of the target")
        return done - q[index]
    raise RuntimeError(f"J{index + 1} could not turn {delta_deg:g} deg in either direction: {last_error}")


def scan_joints(args):
    """The QR scan position: --qr_scan_joints, else QR_SCAN_JOINTS (settings/devices.py)."""
    from suction_pick.settings.devices import QR_SCAN_JOINTS
    j = getattr(args, "qr_scan_joints", None) or QR_SCAN_JOINTS
    return [float(v) for v in j]


def pretilt_joints(args):
    """The pre-tilt position: --qr_pretilt_joints, else QR_PRE_TILT_JOINTS (settings/devices.py)."""
    from suction_pick.settings.devices import QR_PRE_TILT_JOINTS
    j = getattr(args, "qr_pretilt_joints", None) or QR_PRE_TILT_JOINTS
    return [float(v) for v in j]


def j6_more_deg(args) -> float:
    """Further J6 turn (same direction) after the first J6 turn found no code. 0 = off."""
    return float(getattr(args, "qr_j6_more_deg", 0.0) or 0.0)


def turn_j6_more(robot, cell, args, watch, first_turn_deg) -> bool:
    """Continue the J6 turn by --qr_j6_more_deg in the SAME direction as the first turn (first_turn_deg, signed).
    Returns True if J6 moved."""
    more = j6_more_deg(args)
    if not more or not first_turn_deg:
        return False
    sign = 1.0 if first_turn_deg > 0 else -1.0
    done = move_joint(robot, cell, 5, sign * abs(more), J6_LIMIT, args.suction_tool, scaled_vel(args.qr_vel, args),
                      watch, both_ways=False)
    return bool(done)


def extra_j5(args) -> float:
    """Extra J5 tilt after the search poses. With the taught pre-tilt position the tilt IS that position, so 0
    (an old saved setting of 90 deg must not swing the arm away from the taught coordinates)."""
    if getattr(args, "qr_pretilt_pose", True):
        return 0.0
    return float(args.qr_j5_deg or 0.0)


def scan_pose_problem(args, q_from, q_home, walls):
    """Planning check, BEFORE the parcel is touched: the whole arm must stay `--arm_margin` from the cubicle on the
    joint moves  lift -> QR scan position -> (J6 turned) -> pre-tilt position -> (J5 tilted) -> home. The J6 turn
    and J5 tilt are checked in both directions. Returns a description of the problem or None."""
    if walls is None or q_from is None:
        return None
    from suction_pick.robot import arm
    scan = scan_joints(args)
    legs = [("lift -> QR scan position", q_from, scan)]
    more = j6_more_deg(args)
    turns = [args.qr_j6_deg, -args.qr_j6_deg]
    if more:
        turns += [args.qr_j6_deg + abs(more) * np.sign(args.qr_j6_deg), -(args.qr_j6_deg + abs(more) * np.sign(args.qr_j6_deg))]
    j6 = [scan[:5] + [scan[5] + d] for d in turns if abs(scan[5] + d) <= J6_LIMIT]
    if getattr(args, "qr_pretilt_pose", True):
        pre = pretilt_joints(args)
        legs += [("QR scan position -> pre-tilt position", a, pre) for a in j6]
        end = [pre]
    else:
        j5 = extra_j5(args)
        end = [scan[:4] + [scan[4] + d] + scan[5:] for d in ((j5, -j5) if j5 else (0.0,))]
    legs += [("QR search -> home", a, q_home) for a in end + j6]
    for name, a, b in legs:
        d, link, _ = arm.path_clearance(arm.joint_path(a, b), walls)
        if d < args.arm_margin:
            return (f"{name}: the arm ({link}) would come {d:.0f} mm from the cubicle (limit {args.arm_margin:g} mm). "
                    "Teach different QR_SCAN_JOINTS / QR_PRE_TILT_JOINTS or lower --bin_height")
    return None


def drop_joints(args):
    """The drop position: --drop_joints, else DROP_JOINTS (settings/devices.py)."""
    from suction_pick.settings.devices import DROP_JOINTS
    j = getattr(args, "drop_joints", None) or DROP_JOINTS
    return [float(v) for v in j]


def drop_problem(args, q_home, walls):
    """Planning check for home -> drop position -> home (joint moves). Returns a description or None."""
    if walls is None or q_home is None or not getattr(args, "drop_pose", True):
        return None
    from suction_pick.robot import arm
    drop = drop_joints(args)
    for name, a, b in (("home -> drop position", q_home, drop), ("drop position -> home", drop, q_home)):
        d, link, _ = arm.path_clearance(arm.joint_path(a, b), walls)
        if d < args.arm_margin:
            return (f"{name}: the arm ({link}) would come {d:.0f} mm from the cubicle (limit {args.arm_margin:g} mm). "
                    "Teach a different DROP_JOINTS")
    return None


def go_to_drop_pose(robot, cell, args, watch, say=print):
    """To the taught drop position (parcel in the gripper); the parcel is released there."""
    go_to_joints(robot, cell, args, watch, drop_joints(args), "drop position", say, tag="PICK")


def go_to_joints(robot, cell, args, watch, target, label, say=print, tag="QR"):
    """Joint move (parcel in the gripper) to taught joint angles. Fence-watched like every move. Ends with
    wait_still (settle) so the scan can start right after."""
    q = list(call("GetActualJointPosDegree", robot.GetActualJointPosDegree()))
    say(f"[{tag}] moving to the {label} J = {np.round(target, 1).tolist()} "
        f"(largest joint change {float(np.max(np.abs(np.subtract(target, q)))):.0f} deg)")
    with watch(label):
        joint_move(robot, target, args.suction_tool, scaled_vel(VEL_TRAVEL, args))
        cell.wait_still(settle=None)


def go_to_scan_pose(robot, cell, args, watch, say=print):
    """To the taught QR scan position, clear of the side-mounted QR camera (scan + J6 turn happen from here)."""
    go_to_joints(robot, cell, args, watch, scan_joints(args), "QR scan position", say)


def go_to_pretilt_pose(robot, cell, args, watch, say=print):
    """To the taught pre-tilt position: used after the J6 turn found nothing, right before the J5 tilt."""
    go_to_joints(robot, cell, args, watch, pretilt_joints(args), "QR pre-tilt position", say)


def tilt_from_pretilt(robot, cell, args, watch, say=print):
    """No code after the J6 turn: go to the pre-tilt position, then tilt J5 by --qr_j5_deg from there."""
    if getattr(args, "qr_pretilt_pose", True):
        go_to_pretilt_pose(robot, cell, args, watch, say)
    if extra_j5(args):                      # 0 = the tilt is already part of the taught pre-tilt position
        move_joint(robot, cell, 4, extra_j5(args), J5_LIMIT, args.suction_tool, scaled_vel(args.qr_vel, args), watch)


def _raise_problem(cell, target, q_now, max_step_deg=30.0, j5_min_deg=5.0):
    """Why a straight move from the current joints to `target` would fail, or None if it is fine
    (same checks as pick.linear_chain_problem: IK close to the current joints, no wrist singularity,
    no configuration flip)."""
    q = cell.reachable(target, q_now)
    if q is None:
        return "no IK solution from the current joints"
    if abs(q[4]) < j5_min_deg:
        return f"wrist singularity (J5 = {q[4]:.1f} deg)"
    step = float(np.max(np.abs(np.subtract(q, q_now))))
    if step > max_step_deg:
        return f"straight move needs a {step:.0f} deg joint change (configuration flip)"
    return None


def raise_for_scan(robot, cell, args, mv, say=print) -> float:
    """Straight up in BASE Z by args.qr_raise_mm (same orientation) before the first QR scan, so the
    scan, the J6 turn and the J5 tilt all happen high, with room around the parcel. Returns the mm
    actually raised (0 = skipped: qr_raise_mm <= 0, or no usable target).

    The target must have an IK solution from the current joints; if not, half the height is tried,
    then the raise is skipped with a '[QR] cannot raise' warning: the pick is never aborted for this.
    `mv("lin", pose, VEL_LIFT, label)` is the caller's own fence-watched move: whatever it raises
    (FenceStop, Aborted, controller errors) propagates. Call it only when a scan will happen.
    ALWAYS ends with cell.wait_still(): arm still + settle, so the scan can start right after (pass
    an mv that does not settle by itself, see pick.make_movers).
    """
    full = float(getattr(args, "qr_raise_mm", 0.0) or 0.0)
    if full > 0:
        pose = list(cell.gripper_pose())                           # live TCP pose, base frame
        q_now = [float(v) for v in call("GetActualJointPosDegree", robot.GetActualJointPosDegree())]
        for mm in (full, full / 2):
            target = list(pose)
            target[2] += mm                                        # BASE Z; x, y and the angles unchanged
            problem = _raise_problem(cell, target, q_now)
            if problem is None:
                say(f"[QR] raising {mm:g} mm before the scan / tilt")
                mv("lin", target, VEL_LIFT, f"raise {mm:g} mm (QR scan)")
                cell.wait_still()
                return mm
            say(f"[QR] cannot raise {mm:g} mm ({problem})"
                + (": trying half" if mm == full else ": scanning at this height"))
    cell.wait_still()
    return 0.0


def run_qr(args, plan_fn):
    """One pick with the QR check. The QR webcam is opened lazily, shared by the home check and the
    scans, and closed here on every exit."""
    from suction_pick.settings.paths import OUTPUT_DIR
    from suction_pick.vision.qr import QRScanner
    qr_cam = make_qr_camera(args)
    scanner = QRScanner(OUTPUT_DIR / f"qr_{time.strftime('%Y%m%d_%H%M%S')}", camera=qr_cam)
    try:
        return _run_qr(args, plan_fn, scanner, qr_cam)
    finally:
        qr_cam.close()
        from suction_pick.app.cli import KEEP_QR_RUNS, prune_outputs
        prune_outputs(keep=10 ** 9, keep_qr=KEEP_QR_RUNS)      # only the newest 5 qr_ folders are kept


def _run_qr(args, plan_fn, scanner, qr_cam):
    robot, cell, fence = startup(args)
    watch, mv, home = make_movers(cell, robot, fence, args)   # settle policy: see make_movers
    code = start_at_home(args, robot, home)
    if code is not None:
        return code
    qr_state = {"qr": []}
    grasps = measure_and_plan(cell, args, adaptive_plan(plan_fn, args, qr_state))
    if not grasps:
        print("[PLAN] No grasp found.")
        return 1

    now = np.array(call("GetActualJointPosDegree", robot.GetActualJointPosDegree()))
    route = choose_route(cell, grasps, args, now, home_joints(robot), make_arm_walls(robot, args))
    if route is None:
        print("[PLAN] None of the grasps is reachable from here.")
        return 1
    i, g, wps, _ = route
    print(f"[CLEAR] hover / lift {approach_distance(g, args):.0f} mm above the parcel")
    print(f"[PICK] grasp #{i + 1}: {g.n_objects} object(s), cups active {g.active.astype(int).tolist()}, "
          f"tilt {g.tilt_deg:.1f} deg")
    for name, pose in wps.items():
        print(f"   {name:9s} {np.round(pose, 1).tolist()}")
    print(f"   {'home':9s} {np.round(HOME_POSE, 1).tolist()} (flange)")
    print(f"[QR] after the lift: raise {args.qr_raise_mm:g} mm straight up (--qr_raise_mm, 0 = off), "
          f"look for a QR code; if none: J6 {args.qr_j6_deg:+g} deg, then J5 {args.qr_j5_deg:+g} deg; then home")
    arm_walls = make_arm_walls(robot, args)
    if getattr(args, "drop_pose", True):
        print(f"[PICK] after home: drop position J = {np.round(drop_joints(args), 1).tolist()}, release, back home")
        problem = drop_problem(args, home_joints(robot), arm_walls)
        if problem:
            print(f"[PLAN] {problem}")
            return 1
    if getattr(args, "qr_scan_pose", True):
        problem = scan_pose_problem(args, cell.reachable(wps.get("via") or wps["lift"], now), home_joints(robot),
                                    arm_walls)
        print(f"[QR] after the lift: move to the QR scan position J = {np.round(scan_joints(args), 1).tolist()}")
        if problem:
            print(f"[PLAN] {problem}")
            return 1
    if not args.execute:
        print("[DRY RUN] Nothing moved. Add --execute (with --vacuum_do) to pick.")
        return 0

    vacuum = Vacuum(robot, args.vacuum_do, args.tool_io, len(g.active),
                    None if args.release_do < 0 else args.release_do, args.release_time,
                    keep_on=bool(getattr(args, "keep_suction", False)),
                    release_delay=getattr(args, "release_delay", 0.3))
    if input("Type 'y' to pick: ").strip().lower() != "y":
        print("Cancelled.")
        return 0

    try:
        Motor(robot, getattr(args, "motor_do", -1), args.tool_io).on()       # pump on, stays on
        vacuum.set(False)
        vacuum.release_off()
        if "via" in wps:
            mv("ptp", wps["via"], VEL_TRAVEL, "via (above the walls)")
            mv("lin", wps["pre-grasp"], VEL_TRAVEL, "pre-grasp (hover)")
        else:
            mv("ptp", wps["pre-grasp"], VEL_TRAVEL, "pre-grasp (hover)")
        descend_with_suction(mv, vacuum, wps, g, args)                # suction ON only close to the parcel
        time.sleep(args.vacuum_wait)
        if args.vacuum_di is not None and call("GetDI", robot.GetDI(args.vacuum_di, 0)) != 1:
            print("[VACUUM] No vacuum confirmed by the sensor input: releasing and backing off.")
            vacuum.release()
            mv("lin", wps["pre-grasp"], VEL_LIFT, "back off")
            if "via" in wps:
                mv("lin", wps["via"], VEL_LIFT, "up to via (above the walls)")
            home("home")
            return 1
        mv("lin", wps["lift"], VEL_LIFT, "lift")          # box is up
        if "via" in wps:
            mv("lin", wps["via"], VEL_LIFT, "up to via (above the walls)")

        # ---- QR check -------------------------------------------------------------------
        if qr_state["qr"] and not args.qr_search_always:
            data, stage = qr_state["qr"], "home image"
            print(f"[QR] already read before the pick: {data} -> J6 not rotated, J5 not tilted")
        else:
            raise_for_scan(robot, cell, args, mv)           # higher up before the swing to the scan position
            if getattr(args, "qr_scan_pose", True):
                go_to_scan_pose(robot, cell, args, watch)   # away from the side camera, then scan / J6 / J5
            j6_turn = {"deg": 0.0}

            def rotate_j6():
                j6_turn["deg"] = move_joint(robot, cell, 5, args.qr_j6_deg, J6_LIMIT, args.suction_tool,
                                            scaled_vel(args.qr_vel, args), watch)

            data, stage = qr_sequence(
                lambda label: scanner.scan(label, args.qr_timeout),
                rotate_j6,
                lambda: tilt_from_pretilt(robot, cell, args, watch),
                rotate_j6_more=(lambda: turn_j6_more(robot, cell, args, watch, j6_turn["deg"])) if j6_more_deg(args) else None)
        print(f"[QR] result: {data if data else 'no QR code'} (stage: {stage or '-'})")

        home("home")                                       # always back to home
        print("[PICK] Back at the home pose.")
        if getattr(args, "drop_pose", True):               # home -> drop position, release, home
            go_to_drop_pose(robot, cell, args, watch)
            vacuum.release()
            print("[PICK] Released the parcel at the drop position.")
            home("home")
            print("[PICK] Back at the home pose. Done: one parcel.")
            return 0 if data else 2
        if place_wait := min(args.home_wait, 5.0):            # never hold longer than 5 s (params.MAX_HOLD_S)
            for s in range(int(place_wait), 0, -1):
                print(f"[PICK] releasing the parcel in {s} s (Ctrl+C keeps holding it)", end="\r")
                time.sleep(1)
            print()
        vacuum.release()
        print("[PICK] Released the parcel at the home pose. Done: one parcel.")
        return 0 if data else 2                            # 2 = picked, but no QR code seen
    except FenceStop as exc:
        print(f"[FENCE] STOPPED: {exc}. Suction left as it was. Jog the robot clear on the pendant.")
        return 1
    except KeyboardInterrupt:
        robot.StopMotion()
        print("\n[STOP] Ctrl+C -> StopMotion. Vacuum left as it is.")
        return 130
