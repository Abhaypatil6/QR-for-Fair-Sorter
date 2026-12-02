"""Gemini 2 capture through the cube_pick tracker's camera code (V4L2, Y16 depth, rectified).

`capture()` opens the camera, takes one median-filtered image and closes it again (what `plan` /
`bin` / the one-shot `pick` want). `CameraSession` keeps ONE camera open instead: the continuous
loop captures at home and scans for QR codes on the SAME camera (two cannot be open at once, and
opening the Gemini 2 takes seconds).

A camera object (`OrbbecCamera`, or the digital twin's) provides:
    read() -> (bgr uint8, depth float32 metres, received_ns) | None,    .K (3x3),    .stop()
"""

from __future__ import annotations

import threading

import numpy as np


def _open_orbbec():
    from cube_pick.vision.live_tracker import OrbbecCamera  # pyorbbecsdk only needed here
    return OrbbecCamera()


def median_capture(camera, n_frames: int = 5, warmup: int = 10):
    """(bgr, depth_mm, K) from an open camera: per-pixel median depth of n_frames after `warmup`
    discarded frames (exposure settles, frames queued while the arm moved are dropped).

    Depth is aligned to the colour image and both are undistorted, so K is a plain pinhole.
    """
    frames = []
    for _ in range(warmup + n_frames * 4):
        out = camera.read()
        if out is None:
            continue
        frames.append(out)
        if len(frames) >= warmup + n_frames:
            break
    frames = frames[warmup:]
    if len(frames) < n_frames:
        raise RuntimeError(f"Only {len(frames)} camera frames received; check the camera.")
    depth = np.stack([d for _, d, _ in frames]) * 1000.0  # m -> mm
    depth[~np.isfinite(depth) | (depth <= 0)] = np.nan
    depth = np.nan_to_num(np.nanmedian(depth, axis=0), nan=0.0).astype(np.float32)
    return frames[-1][0], depth, np.array(camera.K)   # a copy


class CameraSession:
    """One persistent camera, opened on first use and reused until `close()`.

    camera:  an already-open camera (the twin's, or one the caller opened). The session owns it from
             then on: `close()` stops it and it is NOT reopened (a factory is not guessed, so a
             twin run can never fall back to the real hardware).
    factory: () -> camera, called on first use and again after `close()`. Default: OrbbecCamera.
    Used from one worker thread; the lock only protects the open / close bookkeeping.
    """

    def __init__(self, camera=None, factory=None):
        self._camera = camera
        self._factory = factory if factory is not None else (None if camera is not None else _open_orbbec)
        self._lock = threading.RLock()

    @property
    def is_open(self) -> bool:
        return self._camera is not None

    @property
    def camera(self):
        """The raw camera; opens it on the first call."""
        with self._lock:
            if self._camera is None:
                if self._factory is None:
                    raise RuntimeError("Camera session closed (its camera was handed in, not opened here).")
                self._camera = self._factory()
            return self._camera

    def read(self):
        """One raw frame (bgr, depth_m, received_ns) or None: lets the session stand in for a camera."""
        return self.camera.read()

    def capture(self, n_frames: int = 5, warmup: int = 10):
        """(bgr, depth_mm, K): same maths and outputs as the module-level capture()."""
        return median_capture(self.camera, n_frames, warmup)

    def close(self) -> None:
        with self._lock:
            cam, self._camera = self._camera, None
        if cam is not None:
            cam.stop()


def capture(n_frames: int = 5, warmup: int = 10, camera=None):
    """Return (bgr, depth_mm, K): per-pixel median depth of n_frames (reduces noise).

    camera=None: open the camera, capture, close it (as always). camera=a CameraSession or an open
    raw camera: use it and leave it open (the caller owns it).
    """
    if camera is None:
        cam = _open_orbbec()
        try:
            return median_capture(cam, n_frames, warmup)
        finally:
            cam.stop()
    if hasattr(camera, "capture"):          # CameraSession
        return camera.capture(n_frames, warmup)
    return median_capture(camera, n_frames, warmup)
