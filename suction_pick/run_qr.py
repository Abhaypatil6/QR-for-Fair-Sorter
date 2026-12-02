#!/usr/bin/env python3
"""Suction pick with QR check. Same options as `python run.py pick`:

    python run_qr.py                 dry run, repeated (nothing moves)
    python run_qr.py --execute       REPEATS until Ctrl+C: detect the bin -> scan + plan -> pick -> go higher ->
                                     QR check (J6 / J5 turn only if no code is seen) -> home -> release -> next parcel
                                     two live windows: planning camera (Orbbec) + QR camera (Razer)
    python run_qr.py --sim           SIMULATION: no robot / camera, the same loop on the digital twin, shown live in
                                     RViz2 (3D robot, bin, parcels). --parcels 8  --time_scale 2  --no_rviz
    python run_qr.py --execute --once   one parcel only (the old behaviour, asks 'y' before moving)
    Ctrl+C = finish the parcel in the gripper, then stop. Ctrl+C twice = emergency stop.

Extra options (listed by --help, defined once in app/cli.py):
    --qr_raise_mm (100)  straight up after the lift, BEFORE the QR scan and the J6 / J5 turns (0 = off)
    --qr_camera (-1 = find the Razer by name; or a /dev/video number). QR is never read from the Orbbec
    --qr_j6_deg (90)  --qr_j5_deg (0 = tilt is part of the pre-tilt pose)  --qr_timeout (3 s per look)  --qr_vel (15 %)
    --home_wait (seconds to hold the box at home before release, default 5)
    --qr_search_always (search even if the QR was already read in the home image)
run.py and the rest of your code are not modified: this script only swaps in robot/pick_qr.py.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent

# Search for the repository root containing cube_pick
FOUNDATION_ROOT = Path("/home/abhay/Projects/Foundational-Pose-fairsorter")
for candidate in [REPO_ROOT, FOUNDATION_ROOT]:
    if (candidate / "cube_pick").is_dir():
        if str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
        break

sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != HERE]

from suction_pick.app.cli import main  # noqa: E402
import suction_pick.robot.pick as _pick  # noqa: E402
from suction_pick.robot.pick_qr import run_qr  # noqa: E402

if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--once" in argv:
        _pick.run = run_qr   # cmd_pick() imports `run` from robot.pick when it starts, so this swaps it in memory
        sys.exit(main(["pick"] + [a for a in argv if a != "--once"]))
    sys.exit(main(["loop"] + argv))     # default: the continuous loop, in the terminal (no browser)
