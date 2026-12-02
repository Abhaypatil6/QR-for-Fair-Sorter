"""The continuous pick in the terminal: `python run_qr.py --execute` (= `python run.py loop --execute`).

Both build a Runner (app/runner.py = worker thread + Start / Stop / Emergency-stop state machine) around a
PickStation (robot/cycle.py = one full cycle: detect bin -> plan -> pick -> raise -> QR -> home -> release).
  * real hardware : robot = Fairino FR10, depth/planning camera = Orbbec Gemini 2, QR camera = the webcam
                    at /dev/video<--qr_camera> (default 2). Nothing is opened until you press Connect / Start.
  * --sim         : the digital twin (sim/twin.py): fake robot + fake cameras, NO hardware needed.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
import time

from suction_pick.app import params as params_mod


def build_runner(args, *, sim: bool = False, time_scale: float = 1.0, seed: int = 0, parcels: int = 5,
                 qr_stage: str = "lift", params_path=None):
    """(Runner, cleanup). The station is created lazily on the worker thread (first Connect / Start)."""
    from suction_pick.app.cli import make_plan_fn
    from suction_pick.app.runner import Runner
    from suction_pick.robot.cycle import PickStation

    if sim:                                     # simulation captures never push real ones out of output/
        from suction_pick.settings.paths import OUTPUT_DIR
        args.out_root = OUTPUT_DIR / "sim"
    plan_fn = make_plan_fn(args)
    twin = {}

    def make_station(ctl, report):
        if sim:
            from suction_pick.sim.twin import make_twin
            if not twin:                        # ONE twin for the whole session: parcels survive a reconnect
                twin["robot"], twin["camera"], twin["scene"] = make_twin(
                    seed=seed, n_parcels=parcels, time_scale=time_scale, qr_stage=qr_stage)
            # the twin camera also plays the QR webcam (same read()/stop() shape, QR painted on the held parcel)
            return PickStation(args, plan_fn, ctl=ctl, robot=twin["robot"], camera=twin["camera"],
                               qr_camera=twin["camera"], report=report)
        return PickStation(args, plan_fn, ctl=ctl, report=report)

    kwargs = {}
    if sim:
        kwargs = {"sim": True,
                  "sim_info": lambda: ({"parcels_in_bin": twin["scene"].parcels_in_bin(),
                                        "delivered": twin["scene"].delivered()} if twin else
                                       {"parcels_in_bin": parcels, "delivered": 0}),
                  "sim_refill": lambda n: twin["scene"].refill(n) if twin else None}
    runner = Runner(make_station, params_path=params_path, **kwargs)
    if sim:
        from suction_pick.sim.twin import make_twin
        twin["robot"], twin["camera"], twin["scene"] = make_twin(
            seed=seed, n_parcels=parcels, time_scale=time_scale, qr_stage=qr_stage)
    runner.twin = twin
    return runner, (lambda: None)


def _pick_args(ns):
    """The `pick` namespace the station works with: parsed defaults + what was typed after the command."""
    from suction_pick.app import cli
    keys = {k: v for k, v in vars(ns).items() if k not in ("command",)}
    base = cli.pick_defaults_args()
    for k, v in keys.items():
        if hasattr(base, k):
            setattr(base, k, v)
    return base


def cmd_loop(ns) -> int:
    """Terminal version: repeat until Ctrl+C. 1st Ctrl+C = finish this parcel then stop, 2nd = emergency stop."""
    if ns.sim and not ns.no_rviz:
        from suction_pick.sim.live_rviz import ensure_ros
        ensure_ros()                                  # before any thread: may re-run this command inside ROS 2
    args = _pick_args(ns)
    runner, _ = build_runner(args, sim=ns.sim, time_scale=ns.time_scale, seed=ns.seed, parcels=ns.parcels,
                             qr_stage=ns.qr_stage)
    runner.install_log_capture()
    live = bool(ns.execute) or ns.sim           # simulation: nothing real moves, so the twin always moves
    # terminal run: defaults + what was typed (NOT the web page's saved settings); run_qr.py's --home_wait and
    # --qr_raise_mm are accepted too
    typed = {"raise_mm": ns.raise_mm if ns.raise_mm is not None else ns.qr_raise_mm,
             "home_wait_s": ns.home_wait_s if ns.home_wait_s is not None else ns.home_wait,
             "idle_wait_s": ns.idle_wait_s, "max_cycles": ns.max_cycles,
             "suction_always_on": ns.keep_suction, "motor_do": ns.motor_do, "speed_factor": ns.speed_factor,
             "release_time_s": ns.release_time, "release_delay_s": ns.release_delay, "seam_gap_mm": ns.seam_gap_mm,
             "level_tol_deg": ns.level_tol, "max_table_tilt_deg": ns.max_table_tilt, "suction_start_mm": ns.suction_start_mm,
             "arm_margin_mm": ns.arm_margin, "boxes_per_scan": ns.boxes_per_scan,
             "stop_when_empty": False if ns.wait_when_empty else None}
    settings = params_mod.validate({**params_mod.DEFAULTS,
                                    **{k: v for k, v in typed.items() if v is not None},
                                    "qr_camera_index": ns.qr_camera, "qr_j6_deg": ns.qr_j6_deg,
                                    "qr_j6_more_deg": ns.qr_j6_more_deg, "drop_pose": ns.drop_pose,
                                    "qr_j5_deg": ns.qr_j5_deg, "qr_timeout_s": ns.qr_timeout, "qr_vel": ns.qr_vel,
                                    "bin_height_mm": ns.bin_height})
    if live and not ns.sim and input("LIVE: the robot will move continuously until Ctrl+C. Type 'y' to start: "
                                     ).strip().lower() != "y":
        print("Cancelled.")
        return 0
    window = _LiveViews(not (ns.no_qr_window or ns.no_view))
    view3d = None
    if ns.sim and not ns.no_rviz:
        from suction_pick.sim.live_rviz import LiveRviz
        view3d = LiveRviz(runner.twin["robot"], runner.twin["scene"], args.bin_height).start()
    presses = []

    def on_sigint(signum, frame):
        # The handler runs on the main thread between two bytecodes: it may have interrupted status() while that
        # holds a Runner lock. Taking the same lock here would deadlock the emergency stop, so work in a thread.
        presses.append(time.time())
        first = len(presses) == 1
        os.write(2, (b"\n[STOP] Ctrl+C: finishing this parcel, then stopping (Ctrl+C again = EMERGENCY STOP)\n"
                     if first else b"\n[ESTOP] second Ctrl+C: emergency stop\n"))
        threading.Thread(target=runner.stop if first else runner.estop, daemon=True).start()
    signal.signal(signal.SIGINT, on_sigint)
    try:
        runner.submit("connect")
        _wait_state(runner, ("ready", "error", "halted"), timeout=120, window=window)
        if presses:                                   # Ctrl+C while connecting: do not start at all
            print("[LOOP] cancelled before the loop started")
            return 130
        if runner.status()["state"] != "ready":
            print(f"[LOOP] not started: {runner.status()['message']}")
            return 1
        runner.start(settings, live)
        if presses:                                   # Ctrl+C in the instant between the check and the start
            runner.stop()
        while runner.status()["state"] in ("running", "stopping"):
            if view3d is not None:
                st = runner.status()
                view3d.set_phase(f"cycle {st['counters']['cycles'] + 1}: {st.get('phase') or st['state']}")
            window.show(runner)
            time.sleep(0.1 if window.on else 0.3)
        st = runner.status()
        if st["message"].startswith("No boxes detected"):
            print("\n" + "=" * 60 + f"\n  {st['message']}\n" + "=" * 60)
        print(f"[LOOP] finished: {st['state']} - {st['message']}  counters {st['counters']}")
        if st["state"] in ("halted", "error"):
            print("[LOOP] NOTE: the vacuum was left as it was - a parcel may still be held. Release it on the pendant "
                  "before the next run.")
        return 0 if st["state"] == "ready" else 1
        if view3d is not None and sys.stdin.isatty():
            print("[SIM] finished. The 3D view stays open: press Enter to close it.")
            input()
    finally:
        window.close()
        if view3d is not None:
            view3d.stop()
        runner.shutdown()


class _LiveViews:
    """Two live windows during the terminal run: the planning camera (Orbbec, with the latest plan) and the QR camera
    (Razer, with FOUND / no code). Needs a display; switches itself off without one or if cv2 has no GUI.
    show() is called from the MAIN thread (OpenCV windows must live there)."""

    VIEWS = (("Planning camera (Orbbec)", "cam_view"), ("QR camera (Razer)", "qr_view"))

    def __init__(self, enabled: bool):
        self.on = bool(enabled and (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")))
        self._ver = {}

    def show(self, runner) -> None:
        if not self.on:
            return
        try:
            import cv2
            import numpy as np
            for name, method in self.VIEWS:
                view = getattr(runner, method)()
                if view is not None and view[1] != self._ver.get(name):
                    self._ver[name] = view[1]
                    cv2.imshow(name, cv2.imdecode(np.frombuffer(view[0], np.uint8), cv2.IMREAD_COLOR))
            cv2.waitKey(1)
        except Exception as exc:                          # noqa: BLE001 - no GUI build of OpenCV, etc.
            print(f"[VIEW] live windows off: {exc}")
            self.on = False

    def close(self) -> None:
        if self.on:
            try:
                import cv2
                cv2.destroyAllWindows()
            except Exception:                             # noqa: BLE001
                pass


def _wait_state(runner, states, timeout, window=None):
    end = time.time() + timeout
    while time.time() < end:
        if runner.status()["state"] in states:
            return
        if window:
            window.show(runner)
        time.sleep(0.2)


def add_arguments(sub, parents):
    """Register `loop` on the cli subparsers."""
    def sim_opts(p):
        g = p.add_argument_group("simulation", "no robot / camera needed")
        g.add_argument("--sim", action="store_true", help="Fake robot + cameras (digital twin)")
        g.add_argument("--time_scale", type=float, default=1.0, help="Sim speed: 1 = real time, 10 = 10x faster")
        g.add_argument("--seed", type=int, default=0)
        g.add_argument("--parcels", type=int, default=5, help="Parcels in the simulated bin")
        g.add_argument("--no_rviz", action="store_true", help="Sim: no RViz2 3D view")
        g.add_argument("--qr_stage", default="lift", choices=("lift", "j6", "j5", "never"),
                       help="Sim only: where the held parcel's QR code becomes visible")
    lp = sub.add_parser("loop", parents=parents, help="Continuous pick in the terminal (Ctrl+C = stop)")
    lp.add_argument("--no_view", action="store_true", help="Do not open the two live camera windows")
    lp.add_argument("--no_qr_window", action="store_true", help=argparse.SUPPRESS)
    lp.add_argument("--raise_mm", type=float, dest="raise_mm", default=None)
    lp.add_argument("--home_wait_s", type=float, default=None)
    lp.add_argument("--idle_wait_s", type=float, default=None)
    lp.add_argument("--max_cycles", type=int, default=None)
    lp.add_argument("--wait_when_empty", action="store_true",
                    help="Bin empty: wait and scan again instead of stopping with 'No boxes detected'")
    lp.add_argument("--boxes_per_scan", type=int, default=None, help="Boxes picked per scan of the bin (default 4)")
    sim_opts(lp)
