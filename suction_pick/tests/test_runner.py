"""Runner (suction_pick/app/runner.py) against a FakeStation: no robot, no camera, no numpy needed."""
import io
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

from suction_pick.app import params as params_mod
from suction_pick.app import runner as runner_mod
from suction_pick.app.runner import Runner
from suction_pick.robot.control import Aborted


class StationError(RuntimeError):          # same class name as the real one (the runner matches by name)
    pass


def res(outcome="picked", **kw):
    d = dict(outcome=outcome, detail="", qr=[], qr_stage=None, seconds=1.5, grasp=None, overlay=None)
    d.update(kw)
    return NS(**d)


class FakeStation:
    """Scripted outcomes (list of CycleResult / Exception / callable); repeats the last one when exhausted."""

    def __init__(self, ctl, report, script=None, delay=0.0):
        self.ctl, self.report = ctl, report
        self.script = list(script if script is not None else [res()])
        self.delay = delay
        self.calls = []
        self.cycle_calls = 0
        self.in_cycle = threading.Event()
        self.info_raises = False
        self.fault = None
        self.lock = threading.Lock()

    def _rec(self, name):
        with self.lock:
            self.calls.append(name)

    def connect(self, live):
        self._rec(f"connect:{live}")

    def close(self):
        self._rec("close")

    def go_home(self):
        self._rec("home")
        self.ctl.check()

    def detect_bin(self, params, save=False):
        self._rec(f"detect_bin:{save}")
        return {"source": "detected", "size_mm": [563, 427], "z_mm": 293.0, "date": "x", "shift_mm": 1.5,
                "warning": None}

    def release_vacuum(self):
        self._rec("release")

    def reset_fault(self):
        self._rec("reset_fault")

    def cycle(self, params, live, n):
        self._rec(f"cycle:{n}")
        with self.lock:
            self.cycle_calls += 1
            item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        self.report("phase", label="scan")
        self.in_cycle.set()
        if self.delay:
            self.ctl.sleep(self.delay, stop_ends=False)        # a graceful stop does NOT cut a cycle short
        self.ctl.check()
        if callable(item):
            item = item()
        if isinstance(item, Exception):
            raise item
        return item

    def info(self):
        if self.info_raises:
            raise RuntimeError("boom")
        return {"connected": True, "ip": "10.0.0.1", "mode": "automatic", "fault": self.fault,
                "joints_deg": [0.0] * 6, "flange_mm": [1.0] * 6, "at_home": True}

    def emergency_stop(self):
        self._rec("estop")
        self.ctl.abort()
        return True


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.stations = []
        self.runners = []
        self.script = None
        self.delay = 0.0
        self.make_gate = None
        self.making = threading.Event()

    def make(self, **kw):
        def make_station(ctl, report):
            self.making.set()
            if self.make_gate is not None:
                self.make_gate.wait(5)
            st = FakeStation(ctl, report, self.script, self.delay)
            self.stations.append(st)
            return st
        kw.setdefault("params_path", Path(self.tmp.name) / "p.json")
        r = Runner(make_station, **kw)
        self.runners.append(r)
        self.addCleanup(r.shutdown)
        return r

    @property
    def st(self):
        return self.stations[-1]

    def wait(self, cond, timeout=4.0, what="condition"):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if cond():
                return
            time.sleep(0.01)
        self.fail(f"timeout waiting for {what}; status={self.runners[-1].status()}")

    def wait_state(self, r, state, timeout=4.0):
        self.wait(lambda: r.status()["state"] == state, timeout, f"state {state}")

    def p(self, **kw):
        base = dict(idle_wait_s=0.5)
        base.update(kw)
        return base


class TestLoop(Base):
    def test_start_stop_graceful_finishes_cycle_first(self):
        self.delay = 0.4
        r = self.make()
        r.start(self.p(), True)
        self.wait(lambda: self.stations and self.st.in_cycle.is_set(), what="cycle")
        r.stop()
        self.assertEqual(r.status()["state"], "stopping")
        self.assertFalse(r.status()["can"]["start"])
        self.wait_state(r, "ready")
        s = r.status()
        self.assertEqual(s["counters"]["cycles"], 1)             # the running cycle was completed
        self.assertEqual(s["counters"]["picked"], 1)
        self.assertEqual(s["last_cycle"]["outcome"], "picked")
        self.assertEqual([c for c in self.st.calls if c.startswith("cycle")], ["cycle:1"])
        self.assertNotIn("estop", self.st.calls)
        self.assertIn("connect:True", self.st.calls)

    def test_idle_wait_on_empty_and_interruptible_stop(self):
        self.script = [res("empty")]
        r = self.make()
        r.start(self.p(idle_wait_s=30.0), False)
        self.wait(lambda: r.status()["phase"] == "bin empty - waiting", what="idle phase")
        t0 = time.monotonic()
        r.stop()
        self.wait_state(r, "ready")
        self.assertLess(time.monotonic() - t0, 2.0)
        s = r.status()
        self.assertEqual(s["counters"]["empty_scans"], 1)
        self.assertEqual(s["counters"]["failures"], 0)
        self.assertEqual(self.st.cycle_calls, 1)

    def test_empty_rescans_after_wait(self):
        self.script = [res("empty")]
        r = self.make()
        r.start(self.p(idle_wait_s=0.5), False)
        self.wait(lambda: self.st.cycle_calls >= 2, what="second scan")
        r.stop()
        self.wait_state(r, "ready")

    def test_max_cycles_counts_picks(self):
        self.script = [res("picked", qr=["A"], qr_stage="lift"), res("empty"), res("picked")]
        r = self.make()
        r.start(self.p(max_cycles=2, idle_wait_s=0.5), True)
        self.wait_state(r, "ready", 6)
        s = r.status()
        self.assertEqual(s["counters"]["picked"], 2)
        self.assertEqual(s["counters"]["empty_scans"], 1)
        self.assertEqual(s["counters"]["qr_found"], 1)
        self.assertEqual(s["counters"]["qr_missing"], 1)
        self.assertIn("limit", s["message"])

    def test_dry_run_picked_is_a_scan_not_a_pick(self):
        r = self.make()
        r.start(self.p(max_cycles=2), False)
        self.wait_state(r, "ready")
        c = r.status()["counters"]
        self.assertEqual((c["cycles"], c["picked"], c["qr_missing"]), (2, 0, 0))
        self.assertEqual(r.status()["mode"], "dry")
        self.assertIn("connect:False", self.st.calls)

    def test_max_failures_stops_with_message(self):
        self.script = [res("no_route", detail="x")]
        r = self.make()
        r.start(self.p(max_failures=3), True)
        self.wait_state(r, "ready")
        s = r.status()
        self.assertEqual(s["counters"]["failures"], 3)
        self.assertEqual(s["counters"]["consecutive_failures"], 3)
        self.assertIn("3 failed cycles", s["message"])
        self.assertTrue(s["can"]["start"])

    def test_consecutive_failures_reset_on_success(self):
        self.script = [res("failed"), res("no_vacuum"), res("picked"), res("failed"), res("no_bin"),
                       res("picked", detail="last")]
        r = self.make()
        r.start(self.p(max_failures=3, max_cycles=2), True)
        self.wait_state(r, "ready")
        s = r.status()
        self.assertEqual(s["counters"]["failures"], 4)
        self.assertEqual(s["counters"]["consecutive_failures"], 0)
        self.assertEqual(s["counters"]["picked"], 2)
        self.assertEqual(s["last_cycle"]["detail"], "last")

    def test_station_error_goes_to_error_state(self):
        self.script = [StationError("robot fault 14")]
        r = self.make()
        r.start(self.p(), True)
        self.wait_state(r, "error")
        s = r.status()
        self.assertIn("robot fault 14", s["message"])
        c = s["can"]
        self.assertFalse(c["start"])
        self.assertTrue(c["connect"] and c["reset_fault"] and c["release"] and c["home"] and c["estop"])
        with self.assertRaises(RuntimeError):
            r.start(self.p(), True)
        r.submit("reset_fault")
        self.wait_state(r, "ready")
        self.assertIn("reset_fault", self.st.calls)
        self.assertTrue(r.status()["can"]["start"])

    def test_unexpected_exception_is_error_with_traceback_in_log(self):
        self.script = [KeyError("oops")]
        r = self.make()
        r.start(self.p(), True)
        self.wait_state(r, "error")
        self.assertIn("KeyError", r.status()["message"])
        lines, _ = r.log_since(0)
        tb = [x for x in lines if "Traceback" in x["text"]]
        self.assertTrue(tb and tb[0]["level"] == "error")

    def test_pause_between_cycles_is_interruptible(self):
        r = self.make()
        r.start(self.p(pause_s=30.0), True)
        self.wait(lambda: r.status()["phase"] == "pause", what="pause")
        r.stop()
        self.wait_state(r, "ready", 2)

    def test_report_image_bin_phase_warning(self):
        png = Path(self.tmp.name) / "o.png"
        png.write_bytes(b"\x89PNG\r\n\x1a\nAAAA")
        r = self.make()
        r.submit("connect")
        self.wait_state(r, "ready")
        self.assertIsNone(r.image())
        self.assertEqual(r.status()["image_version"], 0)
        rep = self.st.report
        rep("phase", label="plan")
        rep("image", path=str(png))
        rep("bin", info={"source": "saved", "size_mm": [1, 2], "z_mm": 3.0, "date": "d", "shift_mm": None,
                         "warning": None, "extra": 1})
        rep("warning", text="bin moved")
        rep("nonsense", x=1)
        s = r.status()
        self.assertEqual(s["phase"], "plan")
        self.assertEqual(s["image_version"], 1)
        self.assertEqual(set(s["bin"]), {"source", "size_mm", "z_mm", "date", "shift_mm", "warning"})
        self.assertEqual(s["bin"]["warning"], "bin moved")
        data, mime, ver = r.image()
        self.assertEqual((mime, ver, data[:4]), ("image/png", 1, b"\x89PNG"))
        png.write_bytes(b"\xff\xd8\xff" + b"JJ")
        self.assertEqual(r.image()[2], 1)                        # cached by version
        rep("image", path=str(png))
        self.assertEqual(r.image()[1:], ("image/jpeg", 2))
        png.write_bytes(b"<html>")
        rep("image", path=str(png))
        self.assertIsNone(r.image())
        lines, _ = r.log_since(0)
        self.assertTrue(any(x["level"] == "warn" and "bin moved" in x["text"] for x in lines))


class TestEstop(Base):
    def test_estop_mid_cycle_halts_and_no_more_cycles(self):
        self.delay = 2.0
        r = self.make()
        r.start(self.p(), True)
        self.wait(lambda: self.stations and self.st.in_cycle.is_set(), what="cycle")
        t0 = time.monotonic()
        r.estop()
        self.wait_state(r, "halted")
        self.assertLess(time.monotonic() - t0, 1.0)
        time.sleep(0.2)
        self.assertEqual(self.st.cycle_calls, 1)
        self.assertEqual(self.st.calls.count("estop"), 1)
        c = r.status()["can"]
        self.assertTrue(c["connect"] and c["home"] and c["release"] and not c["start"])
        with self.assertRaises(RuntimeError):
            r.start(self.p(), True)
        r.submit("home")                                         # recovery clears the abort
        self.wait_state(r, "ready")
        self.assertIn("home", self.st.calls)
        r.start(self.p(max_cycles=1), True)
        self.wait_state(r, "ready")
        self.assertEqual(self.st.cycle_calls, 2)

    def test_estop_while_idle_is_halted_at_once_and_twice_is_harmless(self):
        r = self.make()
        r.estop()
        self.assertEqual(r.status()["state"], "halted")
        r.estop()
        self.assertEqual(r.status()["state"], "halted")
        r.submit("connect")                                      # recovery
        self.wait_state(r, "ready")

    def test_estop_twice_while_running(self):
        self.delay = 1.0
        r = self.make()
        r.start(self.p(), True)
        self.wait(lambda: self.stations and self.st.in_cycle.is_set())
        r.estop()
        r.estop()
        self.wait_state(r, "halted")
        r.estop()
        self.assertEqual(r.status()["state"], "halted")

    def test_estop_while_connecting(self):
        self.make_gate = threading.Event()
        r = self.make()
        r.submit("connect")
        self.assertEqual(r.status()["state"], "connecting")
        self.assertFalse(r.status()["can"]["start"])
        self.assertTrue(self.making.wait(3))                     # worker is inside make_station()
        r.estop()                                                # station not built yet
        self.assertEqual(r.status()["state"], "connecting")
        self.make_gate.set()
        self.wait_state(r, "halted")
        self.assertNotIn("connect:False", self.st.calls)         # stopped right after construction
        self.assertTrue(r.status()["can"]["connect"])

    def test_estop_never_raises_when_station_fails(self):
        r = self.make()
        r.submit("connect")
        self.wait_state(r, "ready")
        self.st.emergency_stop = lambda: 1 / 0
        r.estop()
        self.assertEqual(r.status()["state"], "halted")
        self.assertTrue(any("emergency_stop() failed" in x["text"] for x in r.log_since(0)[0]))

    def test_estop_from_other_threads_during_run(self):
        self.delay = 1.0
        r = self.make()
        r.start(self.p(), True)
        self.wait(lambda: self.stations and self.st.in_cycle.is_set())
        ts = [threading.Thread(target=r.estop) for _ in range(6)]
        [t.start() for t in ts]
        [t.join(3) for t in ts]
        self.wait_state(r, "halted")


class TestRules(Base):
    def test_bad_params_value_error(self):
        r = self.make()
        for bad in ({"idle_wait_s": 0.0}, {"nope": 1}, {"max_cycles": "3"}):
            with self.assertRaises(ValueError):
                r.start(bad, False)
        self.assertEqual(r.status()["state"], "disconnected")
        self.assertFalse(self.stations)

    def test_start_refused_while_running_and_jobs_refused(self):
        self.delay = 0.5
        r = self.make()
        r.start(self.p(), True)
        with self.assertRaises(RuntimeError):
            r.start(self.p(), True)
        for job in runner_mod.JOBS:
            with self.assertRaises(RuntimeError, msg=job):
                r.submit(job)
        c = r.status()["can"]
        self.assertEqual([k for k, v in c.items() if v], ["stop", "estop"])
        r.stop()
        self.wait_state(r, "ready")
        with self.assertRaises(ValueError):
            r.submit("fly")

    def test_refused_while_connecting(self):
        self.make_gate = threading.Event()
        r = self.make()
        r.submit("connect")
        with self.assertRaises(RuntimeError):
            r.start(self.p(), False)
        with self.assertRaises(RuntimeError):
            r.submit("home")
        self.make_gate.set()
        self.wait_state(r, "ready")

    def test_jobs_and_can_flags_in_ready(self):
        r = self.make()
        c = r.status()["can"]
        self.assertTrue(c["connect"] and c["start"] and c["estop"])
        self.assertFalse(c["home"] or c["detect_bin"] or c["save_bin"] or c["sim_refill"])
        with self.assertRaises(RuntimeError):
            r.submit("home")
        r.submit("connect")
        self.wait_state(r, "ready")
        c = r.status()["can"]
        self.assertTrue(c["home"] and c["detect_bin"] and c["release"] and c["reset_fault"])
        self.assertFalse(c["save_bin"] or c["sim_refill"])
        r.submit("detect_bin")
        self.wait(lambda: r.status()["can"]["save_bin"], what="save_bin enabled")
        self.assertEqual(r.status()["state"], "ready")
        r.submit("save_bin")
        self.wait(lambda: not r.status()["can"]["start"] is False and "detect_bin:True" in self.st.calls)
        r.submit("release")
        self.wait(lambda: "release" in self.st.calls)

    def test_failed_connect_is_error_and_reconnect_rebuilds(self):
        boom = {"n": 0}

        def make_station(ctl, report):
            st = FakeStation(ctl, report)
            self.stations.append(st)
            if boom["n"] == 0:
                boom["n"] = 1

                def bad(live):
                    raise StationError("controller fault 3")
                st.connect = bad
            return st
        r = Runner(make_station, params_path=Path(self.tmp.name) / "p.json")
        self.addCleanup(r.shutdown)
        r.submit("connect")
        self.wait_state(r, "error")
        self.assertIn("controller fault 3", r.status()["message"])
        self.assertTrue(r.status()["can"]["reset_fault"])
        r.submit("connect")
        self.wait_state(r, "ready")
        self.assertEqual(len(self.stations), 2)
        self.assertIn("close", self.stations[0].calls)

    def test_params_persisted_only_on_successful_start(self):
        path = Path(self.tmp.name) / "saved.json"
        r = self.make(params_path=path)
        with self.assertRaises(ValueError):
            r.start({"raise_mm": 9999}, False)
        self.assertFalse(path.exists())
        r.start(self.p(raise_mm=55.0, max_cycles=1), False)
        self.wait_state(r, "ready")
        self.assertEqual(json.loads(path.read_text())["raise_mm"], 55.0)
        self.assertEqual(r.status()["params"]["raise_mm"], 55.0)
        r2 = self.make(params_path=path)
        self.assertEqual(r2.status()["params"]["raise_mm"], 55.0)

    def test_sim_fields_only_when_sim(self):
        r = self.make()
        s = r.status()
        self.assertFalse(s["sim"])
        self.assertIsNone(s["sim_info"])
        self.assertFalse(s["can"]["sim_refill"])
        refills = []
        r2 = self.make(sim=True, sim_info=lambda: {"parcels_in_bin": 5, "delivered": 0},
                       sim_refill=refills.append)
        s = r2.status()
        self.assertTrue(s["sim"] and s["can"]["sim_refill"])
        self.assertEqual(s["sim_info"], {"parcels_in_bin": 5, "delivered": 0})
        r2.submit("sim_refill")
        self.wait(lambda: refills, what="refill")
        self.wait(lambda: not r2._busy)
        r3 = self.make(sim=True, sim_info=lambda: 1 / 0)
        self.assertIsNone(r3.status()["sim_info"])

    def test_shutdown_while_running(self):
        self.delay = 2.0
        r = self.make()
        r.start(self.p(), True)
        self.wait(lambda: self.stations and self.st.in_cycle.is_set())
        t0 = time.monotonic()
        r.shutdown()
        self.assertLess(time.monotonic() - t0, 3.0)
        self.assertIn("estop", self.st.calls)
        self.assertIn("close", self.st.calls)
        self.assertFalse(r._worker.is_alive())
        with self.assertRaises(RuntimeError):
            r.start(self.p(), False)
        r.shutdown()                                             # idempotent


class TestStatus(Base):
    KEYS = {"state", "phase", "mode", "sim", "message", "since", "counters", "last_cycle", "cycle_started",
            "bin", "robot", "params", "image_version", "log_next", "can", "sim_info"}

    def check_schema(self, s):
        self.assertEqual(set(s), self.KEYS)
        self.assertEqual(set(s["counters"]), {"cycles", "picked", "empty_scans", "failures",
                                              "consecutive_failures", "qr_found", "qr_missing"})
        self.assertEqual(set(s["robot"]), {"connected", "ip", "mode", "fault", "joints_deg", "flange_mm",
                                           "at_home"})
        self.assertEqual(set(s["can"]), {"connect", "start", "stop", "estop", "home", "detect_bin", "save_bin",
                                         "release", "reset_fault", "sim_refill"})
        self.assertEqual(set(s["params"]), set(params_mod.DEFAULTS))
        if s["last_cycle"]:
            self.assertEqual(set(s["last_cycle"]), {"n", "outcome", "qr", "qr_stage", "seconds", "detail"})
        json.dumps(s)

    def test_schema_exact_and_json(self):
        self.script = [res("picked", qr=["BOX-1"], qr_stage="lift")]
        r = self.make()
        self.check_schema(r.status())
        r.start(self.p(max_cycles=1), True)
        self.wait_state(r, "ready")
        s = r.status()
        self.check_schema(s)
        self.assertEqual(s["robot"]["ip"], "10.0.0.1")
        self.assertEqual(s["last_cycle"]["qr"], ["BOX-1"])
        self.assertEqual(s["mode"], "live")

    def test_info_failure_gives_none_fields_and_never_raises(self):
        r = self.make()
        r.submit("connect")
        self.wait_state(r, "ready")
        self.st.info_raises = True
        time.sleep(runner_mod.INFO_CACHE_S + 0.05)
        s = r.status()
        self.check_schema(s)
        self.assertIsNone(s["robot"]["joints_deg"])
        self.assertTrue(s["robot"]["connected"])             # what the runner itself knows
        self.assertEqual(s["robot"]["mode"], "unknown")

    def test_info_is_cached(self):
        r = self.make()
        r.submit("connect")
        self.wait_state(r, "ready")
        n = {"c": 0}
        orig = self.st.info

        def counting():
            n["c"] += 1
            return orig()
        self.st.info = counting
        time.sleep(runner_mod.INFO_CACHE_S + 0.05)
        for _ in range(20):
            r.status()
        self.assertEqual(n["c"], 1)

    def test_slow_info_does_not_block_other_status_calls(self):
        r = self.make()
        r.submit("connect")
        self.wait_state(r, "ready")
        gate = threading.Event()
        self.st.info = lambda: (gate.wait(3), {"connected": True})[1]
        time.sleep(runner_mod.INFO_CACHE_S + 0.05)
        t = threading.Thread(target=r.status)
        t.start()
        time.sleep(0.1)
        t0 = time.monotonic()
        r.status()                                            # refresher busy -> returns without waiting
        self.assertLess(time.monotonic() - t0, 0.5)
        gate.set()
        t.join(3)

    def test_status_hammered_from_threads_during_a_run(self):
        self.script = [res("picked", qr=["Q"]), res("empty"), res("failed"), res("picked")]
        self.delay = 0.05
        r = self.make()
        errors = []
        stop = threading.Event()

        def hammer():
            try:
                while not stop.is_set():
                    self.check_schema(r.status())
                    r.log_since(0)
                    r.image()
            except Exception as exc:                          # noqa: BLE001
                errors.append(exc)
        ts = [threading.Thread(target=hammer, daemon=True) for _ in range(8)]
        self.addCleanup(stop.set)
        [t.start() for t in ts]
        r.start(self.p(max_failures=50), False)
        self.wait(lambda: self.stations, what="station")
        self.wait(lambda: self.st.cycle_calls >= 6, 8, "cycles")
        r.stop()
        self.wait_state(r, "ready", 5)
        stop.set()
        [t.join(3) for t in ts]
        self.assertEqual(errors, [])


class TestLogCapture(Base):
    def test_ring_wraparound_and_cursor(self):
        r = self.make(log_capacity=5)
        for i in range(12):
            r._emit(f"line {i}")
        lines, nxt = r.log_since(0)
        self.assertEqual([x["text"] for x in lines], [f"line {i}" for i in range(7, 12)])
        self.assertEqual([x["seq"] for x in lines], list(range(7, 12)))
        self.assertEqual(nxt, 12)
        self.assertEqual(r.status()["log_next"], 12)
        lines, nxt2 = r.log_since(nxt)
        self.assertEqual((lines, nxt2), ([], 12))
        r._emit("more")
        lines, nxt3 = r.log_since(12)
        self.assertEqual(([x["text"] for x in lines], nxt3), (["more"], 13))
        self.assertEqual(set(lines[0]), {"seq", "t", "text", "level"})
        lines[0]["text"] = "mutated"                          # copies, not the ring's own dicts
        self.assertEqual(r.log_since(12)[0][0]["text"], "more")

    def test_levels_and_ansi(self):
        r = self.make()
        orig_out, orig_err = sys.stdout, sys.stderr
        sys.stdout = io.StringIO()
        sys.stderr = io.StringIO()
        try:
            remove = r.install_log_capture()
            print("\x1b[31m[ABORT] bad\x1b[0m")
            print("[ADAPT] shifted")
            print("WARNING: x")
            print("plain info")
            print("[SKIPPED] y")
            print("ROBOT FAULT 3")
            print("partial ", end="")
            print("line")
            print("progress 10%\rprogress 100%")
            print("Traceback (most recent call last):", file=sys.stderr)
            print('  File "x.py", line 1', file=sys.stderr)
            print("ValueError: z", file=sys.stderr)
            print("after traceback", file=sys.stderr)
            shown = sys.stdout.getvalue()                      # the tee wrote through to the real stream
            self.assertIn("plain info", shown)
            self.assertIn("\x1b[31m", shown)                   # console output is untouched
            remove()
        finally:
            sys.stdout, sys.stderr = orig_out, orig_err
        got = {x["text"]: x["level"] for x in r.log_since(0)[0]}
        self.assertEqual(got["[ABORT] bad"], "error")
        self.assertEqual(got["[ADAPT] shifted"], "warn")
        self.assertEqual(got["WARNING: x"], "warn")
        self.assertEqual(got["plain info"], "info")
        self.assertEqual(got["[SKIPPED] y"], "warn")
        self.assertEqual(got["ROBOT FAULT 3"], "error")
        self.assertEqual(got["partial line"], "info")
        self.assertEqual(got["progress 100%"], "info")
        self.assertEqual(got["Traceback (most recent call last):"], "error")
        self.assertEqual(got['  File "x.py", line 1'], "error")
        self.assertEqual(got["ValueError: z"], "error")
        self.assertEqual(got["after traceback"], "info")

    def test_capture_removal_restores_streams(self):
        r = self.make()
        o, e = sys.stdout, sys.stderr
        try:
            r.install_log_capture()
            r.install_log_capture()                            # idempotent
            self.assertIsNot(sys.stdout, o)
            self.assertIs(sys.stdout.real, o)                   # one layer only
            r.remove_log_capture()
            self.assertIs(sys.stdout, o)
            self.assertIs(sys.stderr, e)
            before = r.status()["log_next"]
            print("after removal")
            self.assertEqual(r.status()["log_next"], before)
        finally:
            sys.stdout, sys.stderr = o, e

    def test_removal_when_someone_wrapped_on_top(self):
        r = self.make()
        o, e = sys.stdout, sys.stderr
        try:
            r.install_log_capture()
            tee = sys.stdout
            wrapper = io.StringIO()
            sys.stdout = wrapper
            r.remove_log_capture()
            self.assertIs(sys.stdout, wrapper)                  # not clobbered
            self.assertFalse(tee.active)
        finally:
            sys.stdout, sys.stderr = o, e

    def test_threaded_prints(self):
        r = self.make(log_capacity=10000)
        o, e = sys.stdout, sys.stderr
        sys.stdout = io.StringIO()
        try:
            r.install_log_capture()

            def spam(k):
                for i in range(200):
                    print(f"t{k} {i}")
            ts = [threading.Thread(target=spam, args=(k,)) for k in range(8)]
            [t.start() for t in ts]
            [t.join(5) for t in ts]
            r.remove_log_capture()
        finally:
            sys.stdout, sys.stderr = o, e
        lines, _ = r.log_since(0)
        self.assertEqual(len(lines), 1600)
        self.assertEqual([x["seq"] for x in lines], list(range(1600)))

    def test_module_imports_without_numpy_or_cv2(self):
        import subprocess
        code = ("import sys; sys.modules['numpy']=None; sys.modules['cv2']=None; "
                "import suction_pick.app.runner")
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             cwd=str(Path(__file__).resolve().parents[2]))
        self.assertEqual(out.returncode, 0, out.stderr)


if __name__ == "__main__":
    unittest.main()
