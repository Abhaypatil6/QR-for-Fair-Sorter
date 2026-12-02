"""Live view of the QR camera, for the web page and the terminal window.

QRView wraps the QR camera (anything with read() -> (bgr, depth, ns) | None, stop(), index):
  * ONE lock serialises every read, so the scanner and the preview never read the webcam at the same time;
  * the newest frame is kept and turned into a small JPEG with a banner ("after lift: looking for a QR code",
    "FOUND BOX-7", "no code") by jpeg() - the web server / terminal only read that, they never touch the camera;
  * a preview thread keeps the picture live while nobody is scanning (the scanner has priority: the preview
    only reads when nothing was read for `idle_s`).
"""

from __future__ import annotations

import re
import threading
import time

import cv2

OK, SEARCHING, NOT_FOUND = True, None, False


class QRView:
    def __init__(self, camera, owns: bool = False, idle_s: float = 0.4, period_s: float = 0.12, width: int = 640):
        self._cam, self._owns = camera, owns
        self.idle_s, self.period_s, self.width = idle_s, period_s, width
        self._lock = threading.RLock()
        self._frame = None
        self._frame_t = 0.0
        self._last_read = 0.0
        self._note, self._ok = "waiting for the first scan", SEARCHING
        self._version = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def index(self):
        return getattr(self._cam, "index", None)

    # ---- the camera interface the scanner uses -------------------------------------------------------------
    def read(self):
        with self._lock:
            out = self._cam.read()
            self._last_read = time.time()
            if out is not None:
                self._frame, self._frame_t, self._version = out[0], self._last_read, self._version + 1
            return out

    def set_note(self, text: str, ok=SEARCHING) -> None:
        self._note, self._ok = str(text), ok

    def stop(self) -> None:
        self.close()

    def close(self) -> None:
        self._stop.set()
        t, self._thread = self._thread, None
        if t is not None and t is not threading.current_thread():
            t.join(timeout=2.0)
        if self._owns and hasattr(self._cam, "close"):
            self._cam.close()
        elif self._owns:
            self._cam.stop()

    # ---- the live preview ----------------------------------------------------------------------------------
    def start(self) -> "QRView":
        if self._thread is None:
            self._stop.clear()
            self._thread = threading.Thread(target=self._preview, name="qr-preview", daemon=True)
            self._thread.start()
        return self

    def _preview(self) -> None:
        while not self._stop.is_set():
            time.sleep(self.period_s)
            if time.time() - self._last_read < self.idle_s:       # the scanner is reading: do not compete
                continue
            try:
                self.read()
            except Exception as exc:                              # noqa: BLE001 - e.g. webcam unplugged
                self._note, self._ok = f"QR camera not available: {str(exc)[:70]}", NOT_FOUND
                self._stop.wait(3.0)

    # ---- the picture ---------------------------------------------------------------------------------------
    def jpeg(self):
        """(JPEG bytes, version) of the newest frame with its banner, or None if no frame was read yet."""
        frame, ver, note, ok = self._frame, self._version, self._note, self._ok
        if frame is None:
            return None
        h, w = frame.shape[:2]
        img = cv2.resize(frame, (self.width, int(h * self.width / w))) if w > self.width else frame.copy()
        colour = {OK: (60, 170, 60), SEARCHING: (0, 150, 255), NOT_FOUND: (60, 60, 220)}[ok]
        cv2.rectangle(img, (0, 0), (img.shape[1], 30), colour, -1)
        text = re.sub(r"[^\x20-\x7e]", "?", note)[:70]
        stale = time.time() - self._frame_t
        if stale > 2.0:
            text += f"  (frame {stale:.0f}s old)"
        cv2.putText(img, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        ok_, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
        return (buf.tobytes(), ver) if ok_ else None


class PlanningView(QRView):
    """Live view of the PLANNING camera (Orbbec Gemini 2, wrapped CameraSession). capture() - the median of several
    frames used to plan - holds the camera for its whole duration, so the live preview never steals a frame from it."""

    def __init__(self, session, owns: bool = True, **kw):
        super().__init__(session, owns=owns, **kw)
        self.set_note("planning camera (live)", OK)

    def capture(self, n_frames: int = 5, warmup: int = 10):
        with self._lock:
            self.set_note("scanning the bin ...", SEARCHING)
            try:
                bgr, depth, K = self._cam.capture(n_frames, warmup)
            finally:
                self._last_read = time.time()
            self._frame, self._frame_t, self._version = bgr, time.time(), self._version + 1
            self.set_note("planning camera (live) - last scan " + time.strftime("%H:%M:%S"), OK)
            return bgr, depth, K
