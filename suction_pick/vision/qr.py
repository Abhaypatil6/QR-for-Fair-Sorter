"""QR-code detection on the wrist camera (colour stream of the Gemini 2). New file, nothing else uses it."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
import numpy as np


def _decode_in_process(bgr: np.ndarray) -> list[str]:
    """Decoded QR strings found in a BGR image ([] if none). Tries the plain image first, then a
    contrast-enhanced and an upscaled version, which helps with small / blurry codes.
    WARNING: OpenCV 5.0's QRCodeDetector can crash the WHOLE process (segfault / abort) on some frames, which no
    try/except catches. Call it only through detect_qr(), which runs it in a separate helper process."""
    if bgr is None or bgr.size == 0:
        return []
    det = cv2.QRCodeDetector()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
    variants = [bgr, clahe, cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)]
    for img in variants:
        try:
            ok, texts, _, _ = det.detectAndDecodeMulti(img)
            found = [t for t in (texts if ok else []) if t]
            if found:
                return found
            text, _, _ = det.detectAndDecode(img)
            if text:
                return [text]
        except cv2.error:
            continue
    return []


def _decoder_worker(conn) -> None:
    """Helper process: decodes the frames it is sent, one at a time."""
    while True:
        try:
            bgr = conn.recv()
        except (EOFError, OSError):
            return
        if bgr is None:
            return
        conn.send(_decode_in_process(bgr))


class _SafeDecoder:
    """Runs the OpenCV decoder in a helper process, so an OpenCV crash on a bad frame cannot take down the robot
    program (with a parcel in the gripper). A crashed / hung helper is restarted; that frame counts as 'no code'."""
    TIMEOUT_S = 5.0

    def __init__(self):
        self._lock = threading.Lock()
        self._proc = self._conn = None
        self.crashes = 0

    def _start(self):
        import multiprocessing as mp
        ctx = mp.get_context("spawn")                    # not fork: the robot program runs several threads
        parent, child = ctx.Pipe()
        proc = ctx.Process(target=_decoder_worker, args=(child,), name="qr-decoder", daemon=True)
        proc.start()
        child.close()
        self._proc, self._conn = proc, parent

    def _kill(self):
        if self._proc is not None:
            if self._proc.is_alive():
                self._proc.kill()
            self._proc.join(timeout=1.0)
        if self._conn is not None:
            self._conn.close()
        self._proc = self._conn = None

    def decode(self, bgr) -> list[str]:
        with self._lock:
            try:
                if self._proc is None or not self._proc.is_alive():
                    self._kill()
                    self._start()
                self._conn.send(np.ascontiguousarray(bgr))
                if not self._conn.poll(self.TIMEOUT_S):
                    raise TimeoutError("QR decoder did not answer")
                return list(self._conn.recv())
            except (EOFError, OSError, BrokenPipeError, TimeoutError) as exc:
                self.crashes += 1
                if self.crashes <= 3 or self.crashes % 50 == 0:
                    print(f"[QR] the OpenCV QR decoder crashed on a frame ({type(exc).__name__}, "
                          f"{self.crashes} so far): frame skipped, decoder restarted")
                self._kill()
                return []

    def close(self):
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.send(None)
                except (OSError, BrokenPipeError):
                    pass
            self._kill()


_DECODER: _SafeDecoder | None = None
_DECODER_LOCK = threading.Lock()


def detect_qr(bgr: np.ndarray) -> list[str]:
    """Decoded QR strings found in a BGR image ([] if none). Crash-safe: see _SafeDecoder."""
    global _DECODER
    if bgr is None or bgr.size == 0:
        return []
    with _DECODER_LOCK:
        if _DECODER is None:
            _DECODER = _SafeDecoder()
    return _DECODER.decode(bgr)


class QRScanner:
    """Looks for a QR code for a few seconds at a time.

    camera: a CameraSession or an open raw camera (read() -> (bgr, depth, ns) | None) to scan with.
    Only one camera can be open on the Gemini 2, so the continuous loop passes its session in; the
    scanner never closes a camera it was given. Without `camera` it opens its own and keeps it
    open until close() (the one-shot run_qr.py).
    """

    def __init__(self, save_dir: Path | None = None, camera=None):
        self.save_dir = Path(save_dir) if save_dir else None
        self._shared = camera
        self._cam = None          # only a camera opened HERE, so close() knows what it may stop

    def _open(self):
        if self._shared is not None:
            return self._shared   # a CameraSession reads (and opens lazily) like a raw camera
        if self._cam is None:
            from cube_pick.vision.live_tracker import OrbbecCamera  # same camera code as vision/camera.py
            self._cam = OrbbecCamera()
        return self._cam

    def scan(self, label: str, timeout: float = 3.0, warmup: int = 5) -> list[str]:
        """Read frames for up to `timeout` s; return the decoded text(s) as soon as a code is seen."""
        cam, t_end, n, last = self._open(), time.time() + timeout, 0, None
        note = getattr(cam, "set_note", None)          # the live QR view (vision/qr_view.py) shows what happens
        if note:
            note(f"{label}: looking for a QR code ...")
        while time.time() < t_end:
            out = cam.read()
            if out is None:
                continue
            n += 1
            if n <= warmup:  # let exposure settle / drop frames captured while moving
                continue
            last = out[0]
            found = detect_qr(last)
            if found:
                if note:
                    note(f"{label}: FOUND {found[0]}", True)
                self._save(label, last, True)
                return found
        if note:
            note(f"{label}: no QR code", False)
        if last is not None:
            self._save(label, last, False)
        return []

    def _save(self, label, bgr, ok):
        if self.save_dir is None:
            return
        self.save_dir.mkdir(parents=True, exist_ok=True)
        name = f"qr_{label.replace(' ', '_')}_{'found' if ok else 'none'}.png"
        cv2.imwrite(str(self.save_dir / name), bgr)

    def close(self):
        """Stop the camera this scanner opened itself; a shared camera stays open for its owner."""
        if self._cam is not None:
            try:
                self._cam.stop()
            finally:
                self._cam = None


class QRWatcher:
    """Reads the QR camera CONTINUOUSLY in a background thread, from the moment the parcel is gripped until it
    is at home: a code seen at ANY moment counts - during the lift, the raise, the swing to the scan position,
    the J6 turn, the tilt, or on the way home. The robot code asks found / wait() at each search step and skips
    the remaining turns as soon as a code was seen.

    camera: the QR webcam (the loop's QRView: its lock keeps the live view and this thread from reading at the
    same time; every frame read here also updates the live view)."""

    def __init__(self, camera, save_dir: Path | None = None, say=print):
        self.cam, self.save_dir, self.say = camera, (Path(save_dir) if save_dir else None), say
        self.found: list[str] = []
        self.stage: str | None = None          # where the robot was when the code was seen
        self.error: str | None = None
        self.frames = 0
        self._label = "lift"
        self._hit = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def set_stage(self, label: str) -> None:
        self._label = label
        note = getattr(self.cam, "set_note", None)
        if note and not self.found:
            note(f"{label}: looking for a QR code (continuous) ...")

    def start(self, label: str = "lift") -> "QRWatcher":
        self.set_stage(label)
        self._thread = threading.Thread(target=self._run, name="qr-watch", daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        last = None
        while not self._stop.is_set():
            try:
                out = self.cam.read()
            except Exception as exc:                      # noqa: BLE001 - webcam unplugged etc.
                self.error = str(exc)
                return
            if out is None:
                self._stop.wait(0.02)
                continue
            self.frames += 1
            last = out[0]
            codes = detect_qr(last)
            if codes:
                self.found, self.stage = codes, self._label
                note = getattr(self.cam, "set_note", None)
                if note:
                    note(f"{self._label}: FOUND {codes[0]}", True)
                self._save(last, True)
                self._hit.set()
                return                                    # found: stop reading (the live view takes over again)
        if last is not None and not self.found:
            self._save(last, False)

    def wait(self, timeout: float, check=None) -> list[str]:
        """Up to `timeout` s for a code (returns at once if one was already seen). check(): e.g. RunControl.check,
        called every 50 ms so an emergency stop is not delayed."""
        end = time.time() + timeout
        while not self._hit.is_set() and time.time() < end and self._thread is not None and self._thread.is_alive():
            if check:
                check()
            self._hit.wait(min(0.05, max(0.0, end - time.time())))
        if not self.found:
            note = getattr(self.cam, "set_note", None)
            if note:
                note(f"{self._label}: no QR code yet", False)
        return list(self.found)

    def stop(self) -> None:
        self._stop.set()
        t, self._thread = self._thread, None
        if t is not None and t is not threading.current_thread():
            t.join(timeout=2.0)

    def _save(self, bgr, ok) -> None:
        if self.save_dir is None:
            return
        self.save_dir.mkdir(parents=True, exist_ok=True)
        name = f"qr_{(self.stage or self._label).replace(' ', '_').replace(':', '')}_{'found' if ok else 'none'}.png"
        cv2.imwrite(str(self.save_dir / name), bgr)
