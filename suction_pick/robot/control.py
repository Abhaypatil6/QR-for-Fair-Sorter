"""Stop control shared by the pick code (worker thread) and the web server / Ctrl+C (other threads).

Two different stops, because they mean different things on a robot that may be holding a parcel:

  * request_stop()  GRACEFUL: finish the parcel in the gripper (go home, release), then end the
                    loop. Only the waiting phases (idle wait, pause, hold at home) end early.
  * abort()         EMERGENCY: the robot has been (or is being) halted; every `check()` from now on
                    raises Aborted, so the worker never sends another motion command. The vacuum
                    is LEFT AS IT IS (switching it off would drop a held parcel).
"""

from __future__ import annotations

import threading
import time


class Aborted(Exception):
    """Emergency stop: halt now, no further robot commands."""


class RunControl:
    def __init__(self):
        self._stop = threading.Event()
        self._abort = threading.Event()

    # -- set from any thread ---------------------------------------------------------------
    def request_stop(self) -> None:
        self._stop.set()

    def abort(self) -> None:
        self._abort.set()
        self._stop.set()

    def reset(self) -> None:
        self._stop.clear()
        self._abort.clear()

    # -- read by the worker ----------------------------------------------------------------
    @property
    def stop_requested(self) -> bool:
        return self._stop.is_set()

    @property
    def aborted(self) -> bool:
        return self._abort.is_set()

    def check(self) -> None:
        """Call before every robot / vacuum command and between phases."""
        if self._abort.is_set():
            raise Aborted("emergency stop")

    def sleep(self, seconds: float, *, stop_ends: bool = True) -> bool:
        """Interruptible sleep. Raises Aborted on an emergency stop. Returns True if the full time
        passed, False if a graceful stop request ended it early (only when stop_ends)."""
        end = time.monotonic() + max(0.0, seconds)
        while True:
            self.check()
            if stop_ends and self._stop.is_set():
                return False
            left = end - time.monotonic()
            if left <= 0:
                return True
            time.sleep(min(0.05, left))
