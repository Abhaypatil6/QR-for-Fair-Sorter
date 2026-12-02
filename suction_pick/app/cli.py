"""Commands of the suction pick. Start them with run.py in the suction_pick folder:

    python run.py demo                       # synthetic scene, no camera/robot
    python run.py bin [--auto]                # choose the bin on the camera image -> data/bin.json
    python run.py plan [--show]               # live camera, plan only (camera frame)
    python run.py plan --replay DIR           # replay a saved capture
    python run.py pick                        # robot: plan in base frame, dry run
    python run.py pick --execute             # suction DO0, release DO1 (2 s pulse)
    python run_qr.py [--execute]             # the same pick + QR check (J6 / J5 search, --qr_raise_mm)
    python run.py loop [--sim] [--execute]   # the same loop in the terminal (Ctrl+C = stop)
(camera = tool 5, suction gripper = tool 1: CAM_TOOL / SUCTION_TOOL in cube_pick/config.py)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np

from suction_pick.vision.affordance import compute_affordance, object_tilts
from suction_pick.settings.config import CAM_TOOL, SUCTION_TOOL, AffordanceParams, Gripper, PlannerParams
from suction_pick.vision.geometry import T_UP_FROM_CAMERA, depth_to_points, transform
from suction_pick.planning.planner import plan
from suction_pick.vision.visualize import affordance_image, overlay

from suction_pick.settings.devices import QR_CAMERA_INDEX, SUCTION_MOTOR_DO
from suction_pick.settings.paths import OUTPUT_DIR as OUT_ROOT  # suction_pick/output
KEEP_RUNS = 5
KEEP_QR_RUNS = 5           # only the newest 5 qr_<stamp> folders (one per picked parcel) are kept
RUN_NAME = re.compile(r"^(demo|plan|pick)_(\d{8}_\d{6})$")
QR_NAME = re.compile(r"^qr_(\d{8}_\d{6})$")
BIN_HEIGHT_DEFAULT = 100.0  # --bin_height default, mm


def prune_outputs(keep=KEEP_RUNS, protect=(), keep_qr=KEEP_QR_RUNS, root=None):
    """Delete all but the newest `keep` run folders (demo_/plan_/pick_<timestamp>) and the newest
    `keep_qr` QR folders (qr_<timestamp>) in OUT_ROOT.

    Folders in `protect` (the run just written, a replayed capture) are never deleted.
    """
    root = Path(root) if root is not None else OUT_ROOT     # output/ (real runs) or output/sim (simulation)
    if not root.is_dir():
        return []
    dirs = [d for d in root.iterdir() if d.is_dir()]
    protect = {Path(x).resolve() for x in protect}
    removed = []
    for pattern, stamp_group, n, what in ((RUN_NAME, 2, keep, "run"), (QR_NAME, 1, keep_qr, "QR")):
        old = sorted((d for d in dirs if pattern.match(d.name)),
                     key=lambda d: pattern.match(d.name).group(stamp_group), reverse=True)[n:]
        gone = []
        for d in old:
            if d.resolve() in protect:
                continue
            shutil.rmtree(d)
            gone.append(d.name)
        if gone:
            print(f"[OUT] removed {len(gone)} older {what} folder(s); keeping the newest {n}")
        removed += gone
    return removed


def build_config(args):
    if args.cups:
        cup_xy = [[float(v) for v in c.split(",")] for c in args.cups.split(";")]
    else:
        cup_xy = [[-args.cup_spacing / 2, 0.0], [args.cup_spacing / 2, 0.0]]
    from suction_pick.settings.config import robot_ee_geometry
    gripper = Gripper(cup_xy=cup_xy, cup_diameter=args.cup_diameter,
                      independent_cups=args.independent_cups, body_radius=args.body_radius,
                      camera_radius=args.camera_radius, **robot_ee_geometry())
    aff = AffordanceParams(flatness=args.flatness, min_height=args.min_height, max_tilt=args.max_tilt,
                           max_range=args.max_range)
    planner = PlannerParams(voxel=args.voxel, min_points_per_voxel=args.min_points,
                            max_tilt=args.max_tilt, max_objects=99 if args.multi_object else 1)
    return gripper, aff, planner


def one_box_only(grasps, surface, gap_mm=8.0, step_mm=4.0):
    """Drop grasps whose cups sit on TWO boxes. Two touching boxes of the same height can merge into one flat region,
    so the region label alone does not catch it. Along the straight line between the active cups (through the TCP),
    every sample must lie within `gap_mm` of a graspable point of the SAME region: the seam between two boxes
    (an edge, a gap, a small step) is not graspable, so a grasp across it is rejected. One KD-tree query, fast."""
    from scipy.spatial import cKDTree
    aff = (surface.score > 0) & np.isfinite(surface.points).all(axis=2)
    if not grasps or not aff.any():
        return grasps, 0
    pts, labs = surface.points[aff], surface.labels[aff]
    tree = cKDTree(pts)
    keep = []
    for g in grasps:
        act = g.cups[g.active]
        regions = {int(r) for r, a in zip(g.cup_labels, g.active) if a}
        if len(regions) > 1:
            continue
        line = np.vstack([act[0], g.tcp, act[-1]]) if len(act) >= 2 else act
        samples = [line[0]]
        for a, b in zip(line[:-1], line[1:]):
            n = max(1, int(np.ceil(np.linalg.norm(b - a) / step_mm)))
            samples += list(a + (b - a) * (np.arange(1, n + 1) / n)[:, None])
        d, idx = tree.query(np.asarray(samples))
        if (d <= gap_mm).all() and set(labs[idx].tolist()) <= regions:
            keep.append(g)
    return keep, len(grasps) - len(keep)


def number_boxes(grasps, tilts, plan=None, match_mm=60.0, same_box=()):
    """Box numbers (1 = picked first) and the grasps sorted by them, so the first reachable grasp is on the
    lowest-numbered box.

    plan=None (first scan of a bin): number every box that has a grasp - highest top surface first (the top box of a
    stack goes before the ones under it), boxes at about the same height nearest the robot base first.
    plan=[{"n", "xyz"}, ...] (the numbers of the FIRST scan, boxes not picked yet): every box seen now gets the number
    of the remembered box whose centre is within `match_mm` (boxes shift a little when a neighbour is picked), so the
    picking order stays the one of the first scan. Boxes that match nothing come after the numbered ones.
    Returns (numbers {region: n}, sorted grasps, boxes [{"n", "region", "xyz"}], fresh) - fresh = a new numbering
    was made (first scan, or none of the remembered boxes is seen any more)."""
    root = {}                                         # regions that are parts of ONE box -> one number

    def find(r):
        while root.get(r, r) != r:
            r = root[r]
        return r
    for ra, rb in same_box:
        ra, rb = find(int(ra)), find(int(rb))
        if ra != rb:
            root[max(ra, rb)] = min(ra, rb)

    def boxes_of(g):
        return [find(int(r)) for r, a in zip(g.cup_labels, g.active) if a and r > 0]
    wanted = {r for g in grasps for r in boxes_of(g)}
    members: dict = {}
    for t in tilts:
        members.setdefault(find(t["region"]), []).append(t)
    info = {r: np.average([np.asarray(t["centre_mm"], float) for t in members[r]], axis=0,
                          weights=[max(1, t["points"]) for t in members[r]]) for r in wanted if r in members}
    numbers, fresh = {}, False
    if plan:
        free = dict(info)
        for item in sorted(plan, key=lambda b: b["n"]):
            if not free:
                break
            r = min(free, key=lambda r: np.linalg.norm(free[r] - np.asarray(item["xyz"], float)))
            if np.linalg.norm(free[r] - np.asarray(item["xyz"], float)) <= match_mm:
                numbers[r] = int(item["n"])
                del free[r]
    if not numbers:                                   # first scan, or the remembered boxes are all gone: renumber
        fresh = True
        order = sorted(info, key=lambda r: (-round(info[r][2] / 15.0), float(np.hypot(info[r][0], info[r][1])), r))
        numbers = {r: i + 1 for i, r in enumerate(order)}
    rank = lambda g: min((numbers[r] for r in boxes_of(g) if r in numbers), default=10 ** 6)
    boxes = [{"n": n, "region": r, "regions": sorted(t["region"] for t in members[r]),
              "xyz": [round(float(v), 1) for v in info[r]]}
             for r, n in sorted(numbers.items(), key=lambda kv: kv[1])]
    every = {t["region"]: numbers[r] for r in numbers for t in members[r]}   # all parts of a box: its number
    return every, sorted(grasps, key=rank), boxes, fresh


MIN_BOX_HEIGHT_MM = 30.0   # with a guessed floor: anything lower than this above it is floor / foam, not a box


def lower_table_to_floor(table, points, region, below_mm=40.0, min_share=0.01):
    """The bin was measured on the TOP of boxes (the box tops at one height make a bigger plane than the floor
    that can still be seen): then a clear share of the points inside the bin lies well BELOW that 'table', and
    every box top counts as table = nothing to pick. Move the table down to the floor actually seen = the LOWEST
    level that has a real share of points (lower boxes are a level too: they must stay ABOVE the floor), refit to
    those floor points (the saved surface may also be tilted).
    Returns ((normal, offset), lowered, floor_mm) - floor_mm = how far below the saved surface the floor is (<= 0)."""
    n, d = table
    pts = points[region] if region is not None else points.reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < 1000:
        return table, False, 0.0
    h = pts @ n + d                                        # height above the measured bin surface, mm
    low = h < -below_mm
    if low.sum() < min_share * len(pts):
        return table, False, 0.0
    # lowest level with enough points (a few holes / noise below the floor do not count)
    need = max(300, int(0.005 * len(pts)))
    edges = np.arange(np.floor(h[low].min() / 5) * 5, -below_mm + 5, 5.0)
    counts, _ = np.histogram(h[low], bins=edges)
    window = np.convolve(counts, np.ones(3, int), mode="same")        # 15 mm window
    idx = np.flatnonzero(window >= need)
    if not len(idx):
        return table, False, 0.0
    level = float(edges[idx[0]] + 7.5)
    band = pts[(h > level - 12) & (h < level + 12)]
    n2, c2 = n, band.mean(axis=0)
    if len(band) >= 300:                                   # refit the floor plane (the saved one may be tilted)
        _, _, vt = np.linalg.svd(band - c2, full_matrices=False)
        cand = vt[2] if vt[2] @ n > 0 else -vt[2]
        if np.degrees(np.arccos(np.clip(cand @ n, -1, 1))) < 10:
            n2 = cand
    floor = float(c2 @ n + d)
    print(f"[BIN] WARNING: the saved bin surface is {-floor:.0f} mm ABOVE the floor seen in the bin (it was measured "
          f"on top of boxes). Planning with the floor found in the image. Measure the bin again with the bin "
          "EMPTY:  python run.py bin")
    return (n2, -float(n2 @ c2)), True, floor


def run_pipeline(bgr, depth, K, points, T_plan_cam, args, out_dir: Path):
    gripper, aff_params, plan_params = build_config(args)
    walls, bin_, table, region = None, None, None, None
    if args.frame_name == "robot base frame" and not args.no_bin:   # virtual bin walls (robot coordinates)
        from suction_pick.robot import workcell
        bin_ = workcell.for_args(args)   # args.bin_override (the loop's fresh detection) or bin.json
        if bin_ is None:
            print("[BIN] No bin.json: no virtual walls. Measure the board with:  python run.py bin")
        else:
            walls = workcell.wall_points(bin_, args.bin_height)
            C, nb = bin_["corners_base"], bin_["normal_base"]
            print(f"[BIN] virtual walls {args.bin_height:g} mm high around the board "
                  f"{bin_['size_mm'][0]:.0f} x {bin_['size_mm'][1]:.0f} mm at z {C[:, 2].mean():.0f} mm "
                  f"(measured {bin_.get('date', '?')})")
            # The bin surface is the table: parcels = things on top of it, inside its outline.
            table = (nb, -float(nb @ C.mean(axis=0)))
            region = workcell.inside_mask(bin_, points)
            table, lowered, floor_mm = lower_table_to_floor(table, points, region)
            if lowered:                             # the floor is a guess: a foam sheet / paper on it is no box
                aff_params.min_height = max(aff_params.min_height, MIN_BOX_HEIGHT_MM)
                walls = workcell.wall_points(bin_, args.bin_height, bottom=floor_mm)   # walls down to that floor
            # Reach the whole bin even if it is further than --max_range (the floor around it is
            # excluded anyway: it is below the bin surface and outside the outline).
            T_cam_base = np.linalg.inv(T_plan_cam)
            far = float((C @ T_cam_base[:3, :3].T + T_cam_base[:3, 3])[:, 2].max())   # farthest bin corner
            if aff_params.max_range > 0 and far + 50 > aff_params.max_range:
                aff_params.max_range = far + 50
                print(f"[BIN] working range extended to {aff_params.max_range:.0f} mm to reach the whole bin")
    t0 = time.monotonic()
    surface = compute_affordance(points, depth, K[0, 0], gripper.cup_radius, aff_params, table=table, region=region,
                                 image=bgr)
    t1 = time.monotonic()
    plan_gripper = gripper
    if walls is not None:
        # The live fence stops the robot when any part comes within --fence_margin of a wall, but the planner
        # only rejects grasps that are INSIDE a wall: a grasp 5 mm from a wall passed the plan and then tripped
        # the fence (and ended a continuous run). Plan with the same margin the fence enforces.
        m = float(getattr(args, "fence_margin", 0.0) or 0.0)
        plan_gripper = replace(gripper, body_radius=gripper.body_radius + m, camera_radius=gripper.camera_radius + m,
                               body_margin=gripper.body_margin + m)
    grasps, info = plan(surface, plan_gripper, plan_params, obstacles=walls)
    if not getattr(args, "multi_object", False):              # ONE box per pick: never a grasp across two boxes
        grasps, dropped = one_box_only(grasps, surface, gap_mm=getattr(args, "seam_gap_mm", 8.0))
        info["dropped_two_boxes"] = dropped
    t2 = time.monotonic()
    print(f"[AFFORDANCE] {surface.stats} ({t1 - t0:.1f} s)")
    for cut in surface.stats.get("cut_off_at_image_edge", []):
        # image direction -> planning-frame direction (camera X = image right, Y = image down)
        axis = {"left": -T_plan_cam[:3, 0], "right": T_plan_cam[:3, 0],
                "top": -T_plan_cam[:3, 1], "bottom": T_plan_cam[:3, 1]}
        d = sum(axis[e] for e in cut["edges"])
        d = d[:2] / (np.linalg.norm(d[:2]) or 1.0)
        print(f"[SKIPPED] A parcel is cut off at the image {'/'.join(cut['edges'])} edge (pixel "
              f"{cut['pixel_centre']}): not picked. Move the camera / HOME_POSE towards "
              f"({d[0]:+.2f}, {d[1]:+.2f}) in the {args.frame_name} XY so it is fully in view.")
    tilts = object_tilts(surface, args.level_tol)
    axes = ("robot base X/Y" if args.frame_name == "robot base frame"
            else "X = image right, Y = image up")
    print(f"[OBJECTS] top-surface tilt vs {tilts[0]['reference'] if tilts else 'table'} "
          f"(pitch along X, roll along Y; {axes}; level = within {args.level_tol:g} deg):")
    for t in tilts:
        print(f"  region {t['region']}: {'TILTED' if t['tilted'] else 'level '} tilt {t['tilt_deg']:5.1f} deg "
              f"(pitch {t['pitch_deg']:+.1f}, roll {t['roll_deg']:+.1f}) at {t['centre_mm']} mm")
    print(f"[PLAN] {info} ({t2 - t1:.1f} s)")
    box_numbers, grasps, boxes, fresh = number_boxes(grasps, tilts, plan=getattr(args, "box_plan", None),
                                                     same_box=surface.stats.get("same_box", []))
    args.last_boxes, args.last_boxes_fresh = boxes, fresh       # read by the continuous loop (robot/cycle.py)
    args.last_seen = len(set(box_numbers.values())) + sum(      # boxes seen at all (numbered + seen without grasp)
        1 for t in tilts if t["region"] not in box_numbers and t["points"] >= 800)
    if boxes:
        print(f"[BOXES] {'NEW numbering (first scan)' if fresh else 'numbers of the first scan'}: "
              + "; ".join(f"BOX {b['n']} = region {b['region']} at {[round(v) for v in b['xyz']]}" for b in boxes))
    for t in tilts:                                  # a box that is seen but not numbered: say why it is not picked
        if t["region"] not in box_numbers and t["points"] >= 800:
            print(f"[BOXES] box (region {t['region']}) at {[round(v) for v in t['centre_mm']]} is SEEN but has no safe "
                  "grasp: both cups do not fit on its top, or the tool would come too close to a wall / a higher box. "
                  "It is tried again at the next scan.")
    for i, g in enumerate(grasps):
        print(f"  #{i + 1}: {g.n_objects} object(s), cups {g.active.astype(int).tolist()} on regions "
              f"{g.cup_labels.tolist()}, TCP {np.round(g.tcp, 1).tolist()} mm, tilt {g.tilt_deg:.1f} deg, "
              f"score {g.score:.1f}")
    out_dir.mkdir(parents=True, exist_ok=True)
    T_cam_plan = np.linalg.inv(T_plan_cam)
    shown, seen_n = [], set()                       # the picture: the best grasp of each box only
    for g in grasps:
        n = next((box_numbers[int(r)] for r, a in zip(g.cup_labels, g.active) if a and int(r) in box_numbers), None)
        if n is None or n not in seen_n:
            shown.append(g)
            seen_n.add(n)
    img = overlay(bgr, surface, shown, K, T_cam_plan, gripper.cup_radius, tilts,
                  gripper=gripper, params=plan_params, box_numbers={b["region"]: b["n"] for b in boxes})
    if bin_ is not None:
        from suction_pick.robot import workcell
        workcell.draw(img, bin_, args.bin_height, K, T_cam_plan)
    cv2.imwrite(str(out_dir / "overlay.png"), img)
    cv2.imwrite(str(out_dir / "affordance.png"), affordance_image(surface))
    (out_dir / "grasps.json").write_text(json.dumps({
        "frame": args.frame_name, "units": "mm", "gripper": asdict(gripper),
        "affordance_params": asdict(aff_params), "planner_params": asdict(plan_params),
        "affordance": surface.stats, "objects": tilts, "planner": info, "box_order": box_numbers,
        "grasps": [g.as_dict() for g in grasps],
    }, indent=2, default=str))
    print(f"[OUT] {out_dir}")
    if getattr(args, "show", False):
        cv2.imshow("suction grasps (Q to close)", np.hstack([
            cv2.imread(str(out_dir / "overlay.png")), cv2.imread(str(out_dir / "affordance.png"))]))
        while cv2.waitKey(50) & 0xFF not in (ord("q"), 27):
            if cv2.getWindowProperty("suction grasps (Q to close)", cv2.WND_PROP_VISIBLE) < 1:
                break
        cv2.destroyAllWindows()
    return surface, grasps, info


def save_capture(out_dir, bgr, depth, K, T_plan_cam):
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / "color.png"), bgr)
    np.save(out_dir / "depth_mm.npy", depth)
    np.save(out_dir / "K.npy", K)
    np.save(out_dir / "T_plan_cam.npy", T_plan_cam)


def stamp():
    return time.strftime("%Y%m%d_%H%M%S")


# ── commands ────────────────────────────────────────────────────────────
def cmd_demo(args):
    from suction_pick.sim import synthetic as S
    args.frame_name = "synthetic camera-up frame"
    depth, _ = S.render()
    gray = cv2.cvtColor(cv2.normalize(-depth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8),
                        cv2.COLOR_GRAY2BGR)
    points = transform(T_UP_FROM_CAMERA, depth_to_points(depth, S.K))
    out = OUT_ROOT / f"demo_{stamp()}"
    _, grasps, _ = run_pipeline(gray, depth, S.K, points, T_UP_FROM_CAMERA, args, out)
    prune_outputs(protect=[out])

    def on(g):
        return [S.box_under(c[:2]) for c, a in zip(g.cups, g.active) if a]
    checks = []
    best = grasps[0] if grasps else None
    if args.multi_object:
        checks.append(("best grasp takes small boxes A and B together",
                       best is not None and sorted(on(best)) == ["small_A", "small_B"]
                       and np.linalg.norm(best.tcp[:2] - [0, 60]) < 5 and abs(best.tcp[2] + 520) < 3))
    else:
        checks.append(("one parcel per grasp: no grasp spans two boxes",
                       bool(grasps) and all(len(set(on(g))) == 1 for g in grasps)))
        checks.append(("small boxes A, B (too small for both cups) are not picked",
                       not any(set(on(g)) & {"small_A", "small_B"} for g in grasps)))
    c = [g for g in grasps if on(g) == ["large_C", "large_C"]]
    checks.append(("both cups on the large box near its centre",
                   bool(c) and np.linalg.norm(c[0].tcp[:2] - [-110, -80]) < 10))
    d = [g for g in grasps if on(g) == ["tilted_D", "tilted_D"]]
    checks.append(("tilted box: approach follows its 20 deg tilt", bool(d) and abs(d[0].tilt_deg - 20) < 3))
    checks.append(("nothing on the 25 mm box (smaller than a cup)",
                   all("tiny_E" not in on(g) for g in grasps)))
    for name, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'}: {name}")
    return 0 if all(ok for _, ok in checks) else 1


def cmd_plan(args):
    args.frame_name = "camera up frame (X right, Y up in image, Z towards camera)"
    if args.replay:
        d = Path(args.replay)
        if d.resolve().name.startswith("pick_"):  # captured by `pick`: saved in robot base coordinates
            args.frame_name = "robot base frame"
        bgr, depth, K = cv2.imread(str(d / "color.png")), np.load(d / "depth_mm.npy"), np.load(d / "K.npy")
        T_plan_cam = np.load(d / "T_plan_cam.npy")
        out = d / f"replan_{stamp()}"
    else:
        from suction_pick.vision.camera import capture
        bgr, depth, K = capture(args.frames)
        T_plan_cam = T_UP_FROM_CAMERA
        out = OUT_ROOT / f"plan_{stamp()}"
        save_capture(out, bgr, depth, K, T_plan_cam)
    points = transform(T_plan_cam, depth_to_points(depth, K))
    _, grasps, _ = run_pipeline(bgr, depth, K, points, T_plan_cam, args, out)
    prune_outputs(protect=[out, args.replay] if args.replay else [out])
    return 0 if grasps else 1


def cmd_bin(args):
    """Measure the board rectangle in robot coordinates and save it as the virtual bin."""
    from suction_pick.robot import workcell
    if args.replay:
        d = Path(args.replay)
        depth, K, T_base_cam = np.load(d / "depth_mm.npy"), np.load(d / "K.npy"), np.load(d / "T_plan_cam.npy")
        if not d.resolve().name.startswith("pick_"):
            raise SystemExit("--replay needs a pick_* capture (saved in robot coordinates).")
        bgr = cv2.imread(str(d / "color.png")) if (d / "color.png").exists() else None
    else:
        from cube_pick.config import CAM_TOOL, SUCTION_TOOL, TOOL_COORDS, connect_robot
        from cube_pick.robot.pick_cube import CAM_RPY_DEFAULT, Cell
        from suction_pick.robot.calibrate import load_cam_calib
        from suction_pick.vision.camera import capture
        robot = connect_robot()
        rpy, xyz, _ = load_cam_calib(CAM_RPY_DEFAULT, TOOL_COORDS[CAM_TOOL][:3])
        cell = Cell(robot, CAM_TOOL, SUCTION_TOOL, 0.0, rpy, cam_xyz=xyz)
        cell.wait_still()
        T_base_cam = cell.flange() @ cell.T_flange_optical
        bgr, depth, K = capture(args.frames)
    points = depth_to_points(depth, K)
    use_window = not args.auto and bgr is not None and bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    if not args.auto and not use_window:
        print("[BIN] No display (or no colour image): automatic choice, no window.")
    if use_window:
        from suction_pick.app.bin_ui import choose
        b = choose(bgr, points, K, T_base_cam, args.max_range)
        if b is None:
            print("[BIN] Cancelled, nothing saved.")
            return 1
        print(f"[BIN] bin = {b['source']}")
    else:
        b = workcell.measure_board(points, K, T_base_cam, args.max_range)
    print(f"[BIN] board {b['size_mm'][0]:.0f} x {b['size_mm'][1]:.0f} mm, flatness {b['flatness_mm']:.1f} mm, "
          f"surface at z {b['corners_base'][:, 2].mean():.0f} mm")
    if b.get("floor_z") is not None:
        print(f"[BIN] floor below it at z {b['floor_z']:.0f} mm (table {b['corners_base'][:, 2].mean() - b['floor_z']:.0f} mm "
              "high): the arm check treats the table as solid down to the floor")
    for i, c in enumerate(b["corners_base"]):
        print(f"   corner {i}: {np.round(c, 1).tolist()} mm")
    if b["cut_sides"]:
        print(f"[BIN] side(s) {b['cut_sides']} (corner i -> i+1) run outside the camera view: there the wall "
              "is where the view ends, not at the real board edge.")
        if not args.allow_partial and not use_window:
            print("[BIN] NOT saved. Move the robot so the whole board is in view and run again, or add "
                  "--allow_partial to keep the visible part (safe: the robot stays inside what it saw).")
            return 1
    workcell.save(b)
    print(f"[BIN] Saved {workcell.BIN_FILE.name}. Every pick now adds walls --bin_height mm high "
          f"(default {BIN_HEIGHT_DEFAULT:g}).")
    return 0


def make_plan_fn(args):
    """plan_fn(bgr, depth, K, points, T_base_cam) -> grasps, the planner of a robot pick (base frame).

    Saves the capture + overlay under output/pick_<stamp>, prints the plan, and refuses (SystemExit)
    when the table looks tilted in robot coordinates (= wrong camera calibration). `plan_fn.last` is
    replaced at every call with {"overlay": Path | None, "stats": dict} (the overlay.png of THIS plan,
    the affordance stats + "n_grasps"), so the continuous loop can show the image of the latest cycle.
    """
    def plan_fn(bgr, depth, K, points, T_base_cam):
        plan_fn.last = {"overlay": None, "stats": {}}     # never show the image of an earlier cycle
        out_root = Path(getattr(args, "out_root", None) or OUT_ROOT)   # simulation: output/sim
        out = out_root / f"pick_{stamp()}"
        save_capture(out, bgr, depth, K, T_base_cam)
        surface, grasps, _ = run_pipeline(bgr, depth, K, points, T_base_cam, args, out)
        plan_fn.last = {"overlay": out / "overlay.png", "stats": {**surface.stats, "n_grasps": len(grasps)}}
        prune_outputs(protect=[out], root=out_root)
        if surface.table is not None:
            # A table that looks tilted in robot coordinates means the camera calibration is
            # wrong: every grasp would land in the wrong place.
            # Compared with the board normal measured during calibration (the real board may be
            # tilted a few degrees); without a calibration, with "level" (base Z).
            from suction_pick.robot.calibrate import CALIB_FILE
            ref, ref_name = np.array([0.0, 0.0, 1.0]), "level (robot base Z)"
            try:
                ref = np.array(json.loads(CALIB_FILE.read_text())["board_normal_base"], float)
                ref_name = "the board measured during calibration"
            except (OSError, KeyError, ValueError):
                pass
            n_t = surface.table[0]
            tilt = float(np.degrees(np.arccos(abs(n_t[2]))))
            dev = float(np.degrees(np.arccos(min(1.0, abs(n_t @ ref) / np.linalg.norm(ref)))))
            print(f"[CHECK] table tilt in robot base frame {tilt:.1f} deg; differs from {ref_name} "
                  f"by {dev:.1f} deg")
            if dev > args.max_table_tilt:
                msg = (f"The table differs by {dev:.1f} deg from {ref_name}: the camera calibration "
                       "does not match the robot (or the board moved). Run:  python run.py calibrate")
                if args.execute and grasps:          # protects a MOVE: with nothing to pick there is no move
                    raise SystemExit(f"[ABORT] {msg}  (or --max_table_tilt if the table really is tilted)")
                print(f"[WARNING] {msg}")
        return grasps
    plan_fn.last = {"overlay": None, "stats": {}}
    return plan_fn


def cmd_pick(args):
    from suction_pick.robot.pick import run
    args.frame_name = "robot base frame"
    if args.release_do >= 0 and args.release_do in args.vacuum_do:
        raise SystemExit(f"DO{args.release_do} is both the suction output (--vacuum_do) and the release output "
                         f"(--release_do). Suction is DO0 and release DO1 by default: just leave out --vacuum_do.")
    return run(args, make_plan_fn(args))


def common_parent():
    """Options shared by demo / plan / pick / sim (gripper, planner tuning, bin walls)."""
    common = argparse.ArgumentParser(add_help=False)
    g = common.add_argument_group("gripper")
    g.add_argument("--cup_spacing", type=float, default=70.0, help="Centre distance of a 2-cup gripper, mm")
    g.add_argument("--cup_diameter", type=float, default=30.0, help="Cup diameter, mm")
    g.add_argument("--cups", help='Other layouts: cup centres in the tool XY plane, mm, e.g. "-35,0;35,0;0,40"')
    g.add_argument("--body_radius", type=float, default=45.0,
                   help="Radius of the suction tool body + flange + wrist for the collision check, mm")
    g.add_argument("--camera_radius", type=float, default=50.0,
                   help="Radius around the wrist camera for the collision check, mm")
    g.add_argument("--multi_object", action="store_true",
                   help="Allow one grasp to pick several parcels at once (the paper's mode). "
                        "Default: one parcel per pick")
    g.add_argument("--independent_cups", action="store_true",
                   help="Each cup has its own valve (allows grasps with only some cups on objects)")
    t = common.add_argument_group("tuning")
    t.add_argument("--seam_gap_mm", type=float, default=8.0,
                   help="One box per pick: the line between the cups must stay within this of graspable surface of "
                        "the same box (the seam between two boxes is not graspable); default 8 mm")
    t.add_argument("--voxel", type=float, default=5.0, help="Voxel size l, mm (paper: 5)")
    t.add_argument("--min_points", type=int, default=3, help="Points for an occupied voxel (paper: >10)")
    t.add_argument("--max_range", type=float, default=1200.0,
                   help="Ignore depth farther than this from the camera, mm (default 1200; 0 = off)")
    t.add_argument("--flatness", type=float, default=2.0, help="Max RMS unevenness under a cup, mm")
    t.add_argument("--min_height", type=float, default=8.0,
                   help="Ignore surfaces lower than this above the table; 0 = keep the table")
    t.add_argument("--max_tilt", type=float, default=45.0, help="Max surface / approach tilt, deg")
    common.add_argument("--frames", type=int, default=5, help="Depth frames to median-filter")
    common.add_argument("--show", action="store_true", help="Show the result window")
    common.add_argument("--bin_height", type=float, default=BIN_HEIGHT_DEFAULT,
                        help="Height of the virtual bin walls around the board, mm "
                             f"(default {BIN_HEIGHT_DEFAULT:g})")
    common.add_argument("--no_bin", action="store_true", help="Ignore the virtual bin walls (bin.json)")
    common.add_argument("--level_tol", type=float, default=5.0,
                        help="An object counts as tilted above this many degrees")
    return common


def pick_parent():
    """The options only the robot pick has (tools, vacuum, route, fence, --execute). ONE parent parser,
    so the `pick` command and the continuous-loop commands share them."""
    pk = argparse.ArgumentParser(add_help=False)
    pk.add_argument("--suction_tool", type=int, default=SUCTION_TOOL,
                    help=f"Fairino tool id of the suction gripper TCP (default {SUCTION_TOOL})")
    pk.add_argument("--cam_tool", type=int, default=CAM_TOOL,
                    help=f"Fairino tool id of the camera TCP (default {CAM_TOOL})")
    pk.add_argument("--cam_yaw", type=float, default=0.0, choices=(0.0, 90.0, 180.0, -90.0))
    pk.add_argument("--use_tool_rotation", action="store_true",
                    help="Trust the camera tool's Rx/Ry/Rz instead of the measured CAM_RPY_DEFAULT")
    pk.add_argument("--vacuum_do", type=int, nargs="+", default=[0],
                    help="Suction output(s): switched ON at the hover point (default DO0)")
    pk.add_argument("--release_do", type=int, default=1,
                    help="Release output: ON when the suction goes off, for --release_time (default DO1; -1 = none)")
    pk.add_argument("--release_delay", type=float, default=0.3,
                    help="Seconds between suction OFF (DO0) and release ON (DO1) (default 0.3)")
    pk.add_argument("--release_time", type=float, default=2.0, help="Seconds the release output stays on (default 2)")
    pk.add_argument("--tool_io", action="store_true", help="Vacuum outputs are on the tool flange (SetToolDO)")
    pk.add_argument("--vacuum_di", type=int, help="Optional vacuum-sensor digital input (1 = vacuum OK)")
    pk.add_argument("--vacuum_wait", type=float, default=0.5, help="Seconds to wait after vacuum on/off")
    pk.add_argument("--approach_mm", type=float, default=60.0, help="Pre-grasp distance along the normal")
    pk.add_argument("--speed_factor", type=float, default=2.0,
                    help="Multiplies the speed of EVERY movement (travel, descent, lift, home, QR moves). 1 = the "
                         "old speeds; default 2; no move ever exceeds 60%% of the controller's maximum")
    pk.add_argument("--keep_suction", action="store_true",
                    help="Keep the GRIPPER suction output (--vacuum_do) on after the release too (default: it goes "
                         "off at the release). For an always-running pump use --motor_do instead")
    pk.add_argument("--motor_do", type=int, default=SUCTION_MOTOR_DO,
                    help="Digital output of the suction MOTOR (pump): ON for the whole run, never switched off "
                         "between cycles; -1 = none (default from suction_pick/settings/devices.py)")
    pk.add_argument("--suction_start_mm", type=float, default=30.0,
                    help="Suction is switched ON when the cups are this far above the parcel (default 30), "
                         "not at the hover point; 0 = at the hover point like before")
    pk.add_argument("--press_mm", type=float, default=3.0, help="Push this far past the surface to seal")
    pk.add_argument("--bin_grow_mm", type=float, default=0.0,
                    help="Move the saved bin outline (yellow) this far OUTWARDS on all sides, mm, e.g. 25 if bin.json is "
                         "smaller than the real bin. Must stay inside the real cardboard walls. Best: measure the bin "
                         "again with the bin EMPTY (python run.py bin)")
    pk.add_argument("--arm_margin", type=float, default=20.0,
                    help="Planned routes keep every arm link at least this far from the cubicle, mm")
    pk.add_argument("--via_clearance", type=float, default=150.0,
                    help="Via point (if needed) is this far above the wall tops, mm")
    pk.add_argument("--no_arm_check", action="store_true", help="Check only the end effector, not the whole arm")
    pk.add_argument("--fence_margin", type=float, default=10.0,
                    help="Live monitor stops the robot if any part comes this close to a virtual wall, mm")
    pk.add_argument("--clearance_mm", type=float, default=30.0,
                    help="Hover / lift at least this far above the highest obstacle near the path (bin rim)")
    pk.add_argument("--lift_mm", type=float, default=100.0, help="Lift straight up after gripping")
    pk.add_argument("--place", type=float, nargs=6, metavar=("X", "Y", "Z", "RX", "RY", "RZ"),
                    help="Place pose of the suction TCP (base frame); omit to hold the object")
    pk.add_argument("--no_home", dest="home", action="store_false",
                    help="Do not return to the home pose after the pick")
    pk.add_argument("--no_start_home", dest="start_home", action="store_false",
                    help="Measure from the current pose instead of moving home first")
    pk.add_argument("--home_vel", type=float, default=20.0, help="Speed (%%) for moves to home")
    pk.add_argument("--max_table_tilt", type=float, default=3.0,
                    help="Refuse to move if the table differs more than this (deg) from the board measured at calibration")
    pk.add_argument("--execute", action="store_true", help="Move the robot (asks for 'y')")
    return pk


def qr_parent():
    """The QR-check options. Defined here once: run_qr.py and the continuous loop use them; plain
    `python run.py pick` accepts but ignores them (it never looks for a QR code)."""
    q = argparse.ArgumentParser(add_help=False)
    g = q.add_argument_group("QR check", "used by run_qr.py and the continuous loop; plain `pick` ignores them")
    g.add_argument("--qr_raise_mm", type=float, default=100.0,
                   help="After the lift go this far straight UP (robot base Z), before the QR scan and before "
                        "the J6 turn / J5 tilt, mm (default 100; 0 = off). Skipped with a warning if not reachable")
    g.add_argument("--qr_camera", type=int, default=QR_CAMERA_INDEX,
                   help="/dev/video number of the webcam that reads the QR codes. Default -1 = find the Razer by name "
                        "(numbers change); a number that belongs to the Orbbec is refused")
    g.add_argument("--qr_j6_deg", type=float, default=90.0, help="J6 rotation if no QR code is seen")
    g.add_argument("--qr_j6_more_deg", type=float, default=30.0,
                   help="If the J6 turn found no code: turn J6 this much MORE (same direction) and look again, "
                        "before the tilt (default 30, 0 = off)")
    g.add_argument("--qr_j5_deg", type=float, default=0.0,
                   help="EXTRA J5 tilt after moving to the pre-tilt position (default 0: the tilt is part of the taught pose)")
    g.add_argument("--qr_timeout", type=float, default=3.0, help="Seconds to look for a code at each pose")
    g.add_argument("--qr_vel", type=float, default=15.0, help="Joint speed (%%) for the J6 / J5 moves")
    g.add_argument("--home_wait", type=float, default=5.0, help="Seconds the parcel is held at home before the release (default 5, maximum 5)")
    g.add_argument("--no_drop_pose", dest="drop_pose", action="store_false",
                   help="Do NOT go to the drop position: hold the parcel at home and release it there (old behaviour)")
    g.add_argument("--drop_joints", type=float, nargs=6, metavar=("J1", "J2", "J3", "J4", "J5", "J6"),
                   help="Drop position, joint angles in degrees (default: DROP_JOINTS in settings/devices.py)")
    g.add_argument("--no_qr_scan_pose", dest="qr_scan_pose", action="store_false",
                   help="Do NOT move to the taught QR scan position after the pick (scan where the lift ended)")
    g.add_argument("--no_qr_pretilt_pose", dest="qr_pretilt_pose", action="store_false",
                   help="Do NOT go to the taught pre-tilt position before the J5 tilt")
    g.add_argument("--qr_pretilt_joints", type=float, nargs=6, metavar=("J1", "J2", "J3", "J4", "J5", "J6"),
                   help="Pre-tilt position, joint angles in degrees (default: QR_PRE_TILT_JOINTS in settings/devices.py)")
    g.add_argument("--qr_scan_joints", type=float, nargs=6, metavar=("J1", "J2", "J3", "J4", "J5", "J6"),
                   help="QR scan position, joint angles in degrees (default: QR_SCAN_JOINTS in settings/devices.py)")
    g.add_argument("--qr_search_always", action="store_true",
                   help="Do the lift / J6 / J5 search even if the QR was already read at home")
    return q


def build_parser():
    """The whole command line (what main() parses). Parents: common_parent(), pick_parent(), qr_parent()."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    common, pick_opts, qr_opts = common_parent(), pick_parent(), qr_parent()
    sub.add_parser("demo", parents=[common], help="Synthetic scene with known answers")
    from suction_pick.robot import io_test
    io_test.add_arguments(sub.add_parser("io", help="Test a digital output, e.g. the suction (DO0) or release (DO1)"))
    sm = sub.add_parser("sim", parents=[common], help="RViz2 simulation of the planned pick (no robot)")
    sm.add_argument("--capture", help="pick_* capture folder to use (default: the newest)")
    sm.add_argument("--no_rviz", action="store_true", help="Only publish the topics, do not start RViz2")
    sm.add_argument("--fps", type=float, default=30.0, help="Animation frames per second")
    sm.add_argument("--approach_mm", type=float, default=60.0)
    sm.add_argument("--clearance_mm", type=float, default=30.0)
    sm.add_argument("--press_mm", type=float, default=3.0)
    sm.add_argument("--lift_mm", type=float, default=100.0)
    sm.add_argument("--arm_margin", type=float, default=30.0)
    sm.add_argument("--via_clearance", type=float, default=150.0)
    bn = sub.add_parser("bin", help="Measure the board outline -> virtual bin walls (robot does not move)")
    bn.add_argument("--replay", help="Measure from a saved pick_* capture instead of the live camera")
    bn.add_argument("--auto", action="store_true",
                    help="No window: take the automatic choice (largest surface fully in view)")
    bn.add_argument("--allow_partial", action="store_true",
                    help="Save even if a board edge is outside the camera view (wall placed where the view ends)")
    bn.add_argument("--frames", type=int, default=5)
    bn.add_argument("--max_range", type=float, default=2500.0,
                    help="Ignore depth beyond this, mm (the nearest large surface is taken as the table)")
    ca = sub.add_parser("calibrate", help="Camera rotation calibration from the board (moves the robot)")
    ca.add_argument("--tilt", type=float, default=15.0, help="Tilt of the calibration poses, deg (default 15)")
    ca.add_argument("--yes", action="store_true", help="Do not ask for confirmation before moving")
    ca.add_argument("--vel", type=float, default=10.0, help="Speed in %% (default 10)")
    ca.add_argument("--frames", type=int, default=5, help="Depth frames per pose")
    ca.add_argument("--max_range", type=float, default=1200.0, help="Ignore depth beyond this, mm")
    ca.add_argument("--suction_tool", type=int, default=SUCTION_TOOL)
    pl = sub.add_parser("plan", parents=[common], help="Live camera (or --replay), no robot")
    pl.add_argument("--replay", help="Folder with color.png, depth_mm.npy, K.npy, T_plan_cam.npy")
    sub.add_parser("pick", parents=[common, pick_opts, qr_opts], help="Robot pick (dry run unless --execute)")
    from suction_pick.app import loop_app
    loop_app.add_arguments(sub, [common, pick_opts, qr_opts])
    return p


def pick_defaults_args(**overrides):
    """The `pick` command's namespace with every default (no argv), plus `overrides`: how the continuous
    loop and the tests build `args`. A name the parser does not know raises TypeError, so a typo never
    becomes a silent setting. `bin_override` (a dict like workcell.load()) is the in-memory bin."""
    args = build_parser().parse_args(["pick"])
    args.frame_name = "robot base frame"
    args.bin_override = None
    unknown = sorted(set(overrides) - set(vars(args)))
    if unknown:
        raise TypeError(f"unknown pick option(s): {', '.join(unknown)}")
    vars(args).update(overrides)
    return args


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "io":
        from suction_pick.robot import io_test
        return io_test.run(args)
    if args.command == "sim":
        from suction_pick.sim.rviz import run as sim
        return sim(args)
    if args.command == "loop":
        from suction_pick.app import loop_app
        return loop_app.cmd_loop(args)
    if args.command == "bin":
        return cmd_bin(args)
    if args.command == "calibrate":
        from suction_pick.robot.calibrate import run as calibrate
        return calibrate(args)
    return {"demo": cmd_demo, "plan": cmd_plan, "pick": cmd_pick}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
