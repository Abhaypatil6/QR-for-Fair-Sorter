"""Runner: the ONE worker thread, the state machine and the loop policy behind the web page.

Threading model (a robot must never see two writers):
  * ONE worker thread owns every call into the station (connect / cycle / home / ...). Jobs reach it
    through a queue; `start()` and `submit()` only validate, flip the state and enqueue.
  * HTTP threads only read `status()` / `log_since()` / `image()`, set flags (`stop`) or call
    `estop()`. A lock guards in-memory fields ONLY; it is never held while talking to the robot.
  * `estop()` works from any thread in any state: `ctl.abort()` first (the worker will not send another
    command), then `station.emergency_stop()` (StopMotion over a fresh connection). The state becomes
    `halted` when the worker has unwound (or at once when nothing was running).

Light on purpose: stdlib + `params` + `robot.control` only, so this module and its tests run without
numpy / cv2 / the robot SDK. The station is built by the caller-supplied `make_station(ctl, report)`.

Counting rules: `cycles` counts every finished cycle. In a DRY run (live=False) a "picked" outcome only
means "a pick would have been planned": it is NOT counted in `picked` (no parcel moved), but it does
count towards `max_cycles` so a dry run with a limit still ends.
"""

from __future__ import annotations

import collections
import queue
import re
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Callable

from suction_pick.app import params as params_mod
from suction_pick.robot.control import Aborted, RunControl

JOBS = ("connect", "home", "detect_bin", "save_bin", "release", "reset_fault", "sim_refill")
SIM_REFILL_N = 5                 # parcels put back by the "sim_refill" job
INFO_CACHE_S = 0.3               # station.info() is polled at most this often by status()
FAILURE_OUTCOMES = ("no_route", "no_vacuum", "failed", "no_bin")

_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[@-Z\\-_]")
_ERROR = re.compile(r"\[ABORT\]|ERROR|Traceback|STOPPED|FAULT")
_WARN = re.compile(r"WARNING|WARN|\[ADAPT\]|\[SKIPPED\]")


def strip_ansi(text: str) -> str:
    return _ANSI.sub("", text)


def detect_level(line: str) -> str:
    if _ERROR.search(line):
        return "error"
    if _WARN.search(line):
        return "warn"
    return "info"


def _is_station_error(exc: BaseException) -> bool:
    """Duck-typed (class name) so this module never imports the robot code."""
    return any(c.__name__ == "StationError" for c in type(exc).__mro__)


def _jsonable(x):
    """Plain python for json.dumps (numpy scalars / arrays, tuples, Paths)."""
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [_jsonable(v) for v in x]
    if isinstance(x, Path):
        return str(x)
    if hasattr(x, "tolist"):
        try:
            return _jsonable(x.tolist())
        except Exception:
            pass
    return str(x)


# ---------------------------------------------------------------------------------------------------
# log ring + stdout/stderr tee
# ---------------------------------------------------------------------------------------------------
class _LogRing:
    def __init__(self, capacity: int):
        self._lock = threading.Lock()
        self._items: collections.deque = collections.deque(maxlen=max(1, int(capacity)))
        self._seq = 0
        self._partial: dict[str, str] = {}
        self._in_tb: dict[str, bool] = {}

    @property
    def next_seq(self) -> int:
        with self._lock:
            return self._seq

    def _append_locked(self, text: str, level: str) -> None:
        self._items.append({"seq": self._seq, "t": time.time(), "text": text, "level": level})
        self._seq += 1

    def append(self, text: str, level: str = "info") -> None:
        text = strip_ansi(str(text)).rstrip()
        if not text:
            return
        with self._lock:
            self._append_locked(text, level)

    def feed(self, stream: str, chunk: str) -> None:
        """Text written to a stream: whole lines go into the ring, the tail waits for its newline.
        A lone carriage return restarts the line (progress bars log their final state only)."""
        chunk = strip_ansi(chunk).replace("\r\n", "\n")
        with self._lock:
            buf = self._partial.get(stream, "")
            for ch in chunk:
                if ch == "\n":
                    self._line_locked(stream, buf)
                    buf = ""
                elif ch == "\r":
                    buf = ""
                else:
                    buf += ch
            self._partial[stream] = buf

    def flush_stream(self, stream: str) -> None:
        with self._lock:
            buf = self._partial.pop(stream, "")
            if buf.strip():
                self._line_locked(stream, buf)

    def _line_locked(self, stream: str, line: str) -> None:
        line = line.rstrip()
        if not line.strip():
            return
        level = detect_level(line)
        in_tb = self._in_tb.get(stream, False)
        if "Traceback" in line:
            self._in_tb[stream] = True
        elif in_tb:
            level = "error"
            if not line.startswith((" ", "\t")):
                self._in_tb[stream] = False          # the final "SomeError: text" line
        self._append_locked(line, level)

    def since(self, seq: int) -> tuple[list[dict], int]:
        with self._lock:
            return [dict(i) for i in self._items if i["seq"] >= seq], self._seq


class _Tee:
    """File-like wrapper: writes to the real stream first (the console keeps working), then feeds the ring."""

    def __init__(self, real, ring: _LogRing, name: str):
        self.real = real
        self._ring = ring
        self._name = name
        self.active = True

    def write(self, s):
        n = self.real.write(s)
        if self.active and isinstance(s, str):
            try:
                self._ring.feed(self._name, s)
            except Exception:
                pass
        return len(s) if n is None else n

    def flush(self):
        self.real.flush()

    def __getattr__(self, name):                     # fileno, isatty, encoding, ...
        return getattr(self.real, name)


# ---------------------------------------------------------------------------------------------------
class Runner:
    def __init__(self, make_station: Callable, *, sim: bool = False, sim_info: Callable | None = None,
                 sim_refill: Callable | None = None, log_capacity: int = 2000, params_path=None):
        self._make_station = make_station
        self._sim = bool(sim)
        self._sim_info = sim_info
        self._sim_refill = sim_refill
        self._params_path = Path(params_path) if params_path is not None else None
        self._ring = _LogRing(log_capacity)
        self.ctl = RunControl()

        self._lock = threading.Lock()            # in-memory fields only, never held during robot calls
        self._state = "disconnected"
        self._since = time.time()
        self._phase = ""
        self._message = ""
        self._live = False
        self._busy = False                       # a job (or the loop) is queued / executing
        self._estop_active = 0                   # estop() calls in flight
        self._closing = False
        self._station = None
        self._connected = False
        self._bin_detected = False
        self._counters = self._zero_counters()
        self._last_cycle: dict | None = None
        self._cycle_started: float | None = None
        self._bin: dict | None = None
        self._image_path: str | None = None
        self._image_version = 0
        self._image_cache: tuple[bytes, str, int] | None = None
        self._params = (params_mod.load_saved(self._params_path) if self._params_path is not None
                        else dict(params_mod.DEFAULTS))

        self._jobs: queue.Queue = queue.Queue()
        self._worker: threading.Thread | None = None

        self._info_lock = threading.Lock()       # guards the info cache fields
        self._info_busy = threading.Lock()       # one refresher at a time; others get the cache
        self._info_cache: tuple[int, float, dict] | None = None
        self._last_ip = None

        self._tees: list[_Tee] = []
        self._orig_streams: dict[str, object] = {}

    # ------------------------------------------------------------------ log capture
    @staticmethod
    def _zero_counters() -> dict:
        return {"cycles": 0, "picked": 0, "empty_scans": 0, "failures": 0, "consecutive_failures": 0,
                "qr_found": 0, "qr_missing": 0}

    def install_log_capture(self) -> Callable[[], None]:
        """Tee sys.stdout / sys.stderr into the log ring (they keep printing to the real streams).
        Idempotent; returns the function that removes the tee again."""
        with self._lock:
            if not self._tees:
                for name in ("stdout", "stderr"):
                    real = getattr(sys, name)
                    tee = _Tee(real, self._ring, name)
                    self._tees.append(tee)
                    self._orig_streams[name] = real
                    setattr(sys, name, tee)
        return self.remove_log_capture

    def remove_log_capture(self) -> None:
        with self._lock:
            tees, self._tees = self._tees, []
        for tee in tees:
            tee.active = False
            name = tee._name
            if getattr(sys, name) is tee:
                setattr(sys, name, tee.real)
            self._ring.flush_stream(name)
        self._orig_streams.clear()

    def _emit(self, text: str, level: str = "info") -> None:
        """Runner's own log line: straight into the ring, echoed to the real console."""
        self._ring.append(text, level)
        tees = self._tees
        stream = tees[0].real if tees else sys.stdout
        try:
            stream.write(text.rstrip() + "\n")
            stream.flush()
        except Exception:
            pass

    def log_since(self, seq: int) -> tuple[list[dict], int]:
        return self._ring.since(int(seq))

    # ------------------------------------------------------------------ station report callback
    def _report(self, kind: str, **data) -> None:
        """Called by the station (worker thread); must never raise."""
        try:
            if kind == "phase":
                with self._lock:
                    self._phase = str(data.get("label", ""))
            elif kind == "image":
                path = data.get("path")
                if path:
                    with self._lock:
                        self._image_path = str(path)
                        self._image_version += 1
                        self._image_cache = None
            elif kind == "bin":
                info = data.get("info")
                if isinstance(info, dict):
                    keys = ("source", "size_mm", "z_mm", "date", "shift_mm", "warning")
                    b = {k: _jsonable(info.get(k)) for k in keys}
                    b["source"] = b["source"] or "none"
                    with self._lock:
                        self._bin = b
            elif kind == "warning":
                text = str(data.get("text", ""))
                self._emit(f"[WARNING] {text}", "warn")
                with self._lock:
                    if self._bin is not None:
                        self._bin["warning"] = text
            # "qr": the result of the cycle carries the data that the page shows
        except Exception:
            pass

    # ------------------------------------------------------------------ read side
    def _can_locked(self) -> dict:
        s = self._state
        active = s in ("running", "stopping", "connecting")
        idle = not (active or self._busy or self._estop_active)
        has_station = self._station is not None
        recover = s in ("ready", "halted", "error")
        return {
            "connect": idle and s in ("disconnected", "ready", "halted", "error"),
            "start": idle and s in ("disconnected", "ready", "halted", "error"),
            "stop": s == "running",
            "estop": True,
            "home": idle and self._connected and recover,
            "detect_bin": idle and self._connected and s == "ready",
            "save_bin": idle and self._connected and s == "ready" and self._bin_detected,
            "release": idle and has_station and recover,
            "reset_fault": idle and has_station and recover,
            "sim_refill": idle and self._sim and self._sim_refill is not None
            and s in ("disconnected", "ready", "halted", "error"),
        }

    def _robot_default(self, connected: bool) -> dict:
        return {"connected": connected, "ip": self._last_ip, "mode": "unknown", "fault": None,
                "joints_deg": None, "flange_mm": None, "at_home": None}

    def _robot_info(self) -> dict:
        """station.info() with a short cache; any failure -> empty (None) fields, never an exception."""
        with self._lock:
            station, connected = self._station, self._connected
        if station is None:
            return self._robot_default(False)
        now = time.monotonic()
        with self._info_lock:
            cache = self._info_cache
        if cache is not None and cache[0] == id(station) and now - cache[1] < INFO_CACHE_S:
            return dict(cache[2])
        if not self._info_busy.acquire(blocking=False):
            return dict(cache[2]) if cache is not None else self._robot_default(connected)
        try:
            raw = station.info()
            fault = raw.get("fault")
            mode = raw.get("mode")
            info = {
                "connected": bool(raw.get("connected")),
                "ip": raw.get("ip"),
                "mode": mode if isinstance(mode, str) else "unknown",
                "fault": _jsonable(list(fault)) if fault else None,
                "joints_deg": _jsonable(raw.get("joints_deg")),
                "flange_mm": _jsonable(raw.get("flange_mm")),
                "at_home": raw.get("at_home"),
            }
            if info["ip"]:
                self._last_ip = info["ip"]
        except Exception:
            info = self._robot_default(connected)
        finally:
            self._info_busy.release()
        with self._info_lock:
            self._info_cache = (id(station), now, info)
        return dict(info)

    def status(self) -> dict:
        robot = self._robot_info()
        sim_info = None
        if self._sim and self._sim_info is not None:
            try:
                sim_info = _jsonable(self._sim_info())
            except Exception:
                sim_info = None
        log_next = self._ring.next_seq
        with self._lock:
            return {
                "state": self._state,
                "phase": self._phase,
                "mode": "live" if self._live else "dry",
                "sim": self._sim,
                "message": self._message,
                "since": self._since,
                "counters": dict(self._counters),
                "last_cycle": dict(self._last_cycle) if self._last_cycle else None,
                "cycle_started": self._cycle_started,
                "bin": dict(self._bin) if self._bin else None,
                "robot": robot,
                "params": dict(self._params),
                "image_version": self._image_version,
                "log_next": log_next,
                "can": self._can_locked(),
                "sim_info": sim_info,
            }

    def image(self) -> tuple[bytes, str, int] | None:
        with self._lock:
            path, version, cache = self._image_path, self._image_version, self._image_cache
        if cache is not None and cache[2] == version:
            return cache
        if not path:
            return None
        try:
            data = Path(path).read_bytes()
        except OSError:
            return None
        if data[:8] == b"\x89PNG\r\n\x1a\n":
            mime = "image/png"
        elif data[:3] == b"\xff\xd8\xff":
            mime = "image/jpeg"
        else:
            return None
        result = (data, mime, version)
        with self._lock:
            if self._image_version == version:
                self._image_cache = result
        return result

    def cam_view(self):
        """(JPEG bytes, version) of the live planning-camera (Orbbec) view, or None."""
        fn = getattr(self._station, "cam_view_jpeg", None)
        try:
            return fn() if fn else None
        except Exception:                                  # noqa: BLE001
            return None

    def qr_view(self):
        """(JPEG bytes, version) of the live QR camera view, or None (no station / no frame yet)."""
        fn = getattr(self._station, "qr_view_jpeg", None)
        try:
            return fn() if fn else None
        except Exception:                                  # noqa: BLE001 - a picture must never break the server
            return None

    # ------------------------------------------------------------------ commands (any thread)
    def _set_state_locked(self, state: str, message: str | None = None) -> None:
        if state != self._state:
            self._state = state
            self._since = time.time()
        if message is not None:
            self._message = message

    def _enqueue_locked(self, name: str, payload=None) -> None:
        self._busy = True
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(target=self._worker_main, name="runner-worker", daemon=True)
            self._worker.start()
        self._jobs.put((name, payload))

    def start(self, params: dict, live: bool) -> None:
        values = params_mod.validate(params)                      # ValueError
        with self._lock:
            if self._closing:
                raise RuntimeError("the runner is shut down")
            s = self._state
            if s in ("running", "stopping", "connecting") or self._busy:
                raise RuntimeError(f"cannot start: the robot is busy ({s})")
            if self._estop_active:
                raise RuntimeError("cannot start: an emergency stop is being sent")
            # From 'halted' / 'error' Start is allowed too: every cycle re-checks the controller (an active fault is
            # still refused with its message) and a parcel left in the gripper blocks the pick until 'Release vacuum'.
            self.ctl.reset()
            self._counters = self._zero_counters()
            self._last_cycle = None
            self._cycle_started = None
            self._bin_detected = False
            self._params = values
            self._live = bool(live)
            self._phase = ""
            self._set_state_locked("running", "")
            self._enqueue_locked("loop", (dict(values), bool(live)))
        if self._params_path is not None:
            try:
                params_mod.save(values, self._params_path)
            except OSError as exc:
                self._emit(f"[WARNING] could not save the settings: {exc}", "warn")
        self._emit(f"[RUN] loop started ({'LIVE' if live else 'dry run'})")

    def stop(self) -> None:
        """Graceful: the parcel in the gripper is finished first."""
        with self._lock:
            if self._state != "running":
                return
            self._set_state_locked("stopping", "Stopping after this parcel")
            self.ctl.request_stop()
        self._emit("[RUN] stop requested - finishing the current cycle")

    def estop(self) -> None:
        """Emergency stop from ANY thread in ANY state. Never raises, safe to repeat."""
        station = None
        try:
            with self._lock:
                self._estop_active += 1
                self.ctl.abort()                                   # first: no further commands
                station = self._station
                if not self._busy and self._state != "halted":
                    self._set_state_locked("halted", "Emergency stop")
                    self._phase = ""
                elif self._busy:
                    self._message = "Emergency stop requested"
            self._emit("[ESTOP] emergency stop requested", "error")
            if station is not None:
                try:
                    station.emergency_stop()
                except Exception as exc:
                    self._emit(f"[ESTOP] emergency_stop() failed: {exc!r} - use the pendant E-stop", "error")
        except Exception as exc:                                   # noqa: BLE001 - estop must not raise
            try:
                self._emit(f"[ESTOP] internal error: {exc!r}", "error")
            except Exception:
                pass
        finally:
            with self._lock:
                self._estop_active = max(0, self._estop_active - 1)

    def submit(self, job: str) -> None:
        if job not in JOBS:
            raise ValueError(f"unknown job '{job}'")
        with self._lock:
            if self._closing:
                raise RuntimeError("the runner is shut down")
            if self._estop_active:
                raise RuntimeError("an emergency stop is being sent - try again in a moment")
            if not self._can_locked().get(job):
                raise RuntimeError(f"'{job}' is not allowed now (state '{self._state}')")
            self.ctl.reset()                                       # recovery from halted / stale flags
            self._phase = job.replace("_", " ")
            if job == "connect":
                self._set_state_locked("connecting", "")
            self._enqueue_locked(job)

    def shutdown(self) -> None:
        """Server exit / Ctrl+C: emergency-stop what is running, let the worker unwind, close the station."""
        with self._lock:
            if self._closing:
                return
            self._closing = True
            active = self._busy or self._state in ("running", "stopping", "connecting")
            worker = self._worker
        if active:
            self.estop()
        self._jobs.put(None)
        if worker is not None:
            worker.join(timeout=5.0)
            if worker.is_alive():
                self._emit("[RUN] worker did not stop within 5 s", "error")
        self.remove_log_capture()

    # ------------------------------------------------------------------ worker thread
    def _worker_main(self) -> None:
        while True:
            item = self._jobs.get()
            if item is None:
                break
            name, payload = item
            new_state, message = None, None
            try:
                if self._closing:
                    raise Aborted("shutting down")
                self.ctl.check()
                new_state, message = self._execute(name, payload)
            except Aborted:
                new_state, message = "halted", "Emergency stop - robot halted"
            except Exception as exc:                               # noqa: BLE001
                new_state, message = self._failure(name, exc)
            self._settle(new_state, message)
        station, self._station = self._station, None
        if station is not None:
            try:
                station.close()
            except Exception as exc:
                self._emit(f"[RUN] station.close() failed: {exc!r}", "warn")

    def _failure(self, job: str, exc: Exception) -> tuple[str | None, str]:
        if _is_station_error(exc):
            self._emit(f"[ERROR] {exc}", "error")
            return "error", str(exc)
        for line in traceback.format_exc().rstrip().splitlines():
            self._emit(line, "error")
        text = f"{type(exc).__name__}: {exc}"
        if job in ("detect_bin", "save_bin"):                       # nothing moved: stay usable
            return None, text
        return "error", text

    def _settle(self, new_state: str | None, message: str | None) -> None:
        """End of a job. Idle flag and state change in ONE critical section so a concurrent estop() is
        never lost: it either sees busy (and the abort flag is seen here) or sets 'halted' itself."""
        with self._lock:
            if self.ctl.aborted:
                new_state, message = "halted", "Emergency stop - robot halted"
            if new_state is None or new_state in ("running", "stopping", "connecting"):
                new_state = self._state if self._state not in ("running", "stopping", "connecting") else "ready"
            self._set_state_locked(new_state, message)
            self._phase = ""
            self._cycle_started = None
            self._busy = False

    def _build_station(self, live: bool) -> None:
        """(Re)build + connect. Assigned BEFORE connect() so estop() can reach a station that is still
        connecting; checked after construction so an estop during make_station() stops right here."""
        old, self._station = self._station, None
        held = bool(getattr(old, "_holding", False))     # a parcel may still be in the gripper after estop / error
        self._connected = False
        self._info_cache = None
        if old is not None:
            try:
                old.close()
            except Exception as exc:
                self._emit(f"[RUN] station.close() failed: {exc!r}", "warn")
        with self._lock:
            self._bin_detected = False
        station = self._make_station(self.ctl, self._report)
        if held:
            station._holding = True
        self._station = station
        self.ctl.check()
        station.connect(live)
        self._connected = True

    def _execute(self, name: str, params) -> tuple[str | None, str | None]:
        if name == "loop":
            return self._run_loop(*params)
        if name == "connect":
            self._build_station(self._live)
            self._emit("[RUN] connected")
            return "ready", ""
        if name == "sim_refill":
            self._sim_refill(SIM_REFILL_N)
            self._emit(f"[RUN] bin refilled ({SIM_REFILL_N} parcels)")
            return None, None
        station = self._station
        if station is None:
            raise RuntimeError("no station: Connect first")
        with self._lock:
            values = dict(self._params)
        if name == "home":
            station.go_home()
            return "ready", ""
        if name == "release":
            station.release_vacuum()
            return None, "Vacuum released"
        if name == "reset_fault":
            station.reset_fault()
            return ("ready" if self._connected else "disconnected"), "Fault reset"
        if name in ("detect_bin", "save_bin"):
            info = station.detect_bin(values, save=(name == "save_bin"))
            if name == "detect_bin":
                with self._lock:
                    self._bin_detected = True
                if isinstance(info, dict):
                    self._report("bin", info=info)
            return None, "Bin saved" if name == "save_bin" else "Bin detected"
        raise ValueError(f"unknown job '{name}'")

    def _run_loop(self, params: dict, live: bool) -> tuple[str, str]:
        result = self._run_loop_inner(params, live)
        station = self._station
        if live and result[0] == "ready" and station is not None and hasattr(station, "suction_off"):
            try:                                        # nothing is held after a clean end: the pump can go off
                station.suction_off()
            except Exception as exc:                    # noqa: BLE001
                self._emit(f"[WARNING] could not switch the suction off: {exc}", "warn")
        return result

    def _run_loop_inner(self, params: dict, live: bool) -> tuple[str, str]:
        ctl = self.ctl
        if self._station is None or not self._connected:
            with self._lock:
                self._phase = "connecting"
            self._build_station(live)
        else:
            self._station.connect(live)                             # idempotent; ensures automatic mode if live
        station = self._station
        goal = 0                                                    # picks (live) or would-be picks (dry)
        max_cycles = params["max_cycles"]
        max_failures = params["max_failures"]
        while True:
            ctl.check()
            if ctl.stop_requested:
                return "ready", "Stopped"
            with self._lock:
                n = self._counters["cycles"] + 1
                self._cycle_started = time.time()
            res = station.cycle(dict(params), live, n)
            outcome = getattr(res, "outcome", "failed")
            qr = [str(q) for q in (getattr(res, "qr", None) or [])]
            with self._lock:
                c = self._counters
                c["cycles"] += 1
                self._cycle_started = None
                self._last_cycle = {"n": n, "outcome": outcome, "qr": qr,
                                    "qr_stage": getattr(res, "qr_stage", None),
                                    "seconds": float(getattr(res, "seconds", 0.0) or 0.0),
                                    "detail": str(getattr(res, "detail", "") or "")}
                overlay = getattr(res, "overlay", None)
                if overlay:
                    self._image_path = str(overlay)
                    self._image_version += 1
                    self._image_cache = None
                if outcome == "picked":
                    c["consecutive_failures"] = 0
                    if live:
                        c["picked"] += 1
                        if qr:
                            c["qr_found"] += 1
                        elif params["qr_enabled"]:
                            c["qr_missing"] += 1
                    goal += 1
                elif outcome == "empty":
                    c["empty_scans"] += 1
                else:
                    c["failures"] += 1
                    c["consecutive_failures"] += 1
                give_up = outcome not in ("picked", "empty") and c["consecutive_failures"] >= max_failures
                nfail = c["consecutive_failures"]
            self._emit(f"[RUN] cycle {n}: {outcome}" + (f" - {self._last_cycle['detail']}"
                                                        if self._last_cycle["detail"] else ""))
            if give_up:
                return "ready", f"Stopped: {nfail} failed cycles in a row (last: {outcome})"
            if outcome == "picked" and max_cycles and goal >= max_cycles:
                return "ready", f"Done: {goal} picks (limit reached)"
            if outcome == "empty" and params["stop_when_empty"]:
                with self._lock:
                    picked = c["picked"] if live else goal
                self._emit("[RUN] NO BOXES DETECTED in the bin -> stopping")
                return "ready", f"No boxes detected - stopped ({picked} box(es) picked in this run)"
            if outcome == "empty":
                with self._lock:
                    self._phase = "bin empty - waiting"
                if not ctl.sleep(params["idle_wait_s"]):
                    return "ready", "Stopped"
            if params["pause_s"] > 0:
                with self._lock:
                    self._phase = "pause"
                if not ctl.sleep(params["pause_s"]):
                    return "ready", "Stopped"
