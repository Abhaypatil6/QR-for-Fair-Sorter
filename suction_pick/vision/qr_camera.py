"""The camera used ONLY for reading QR codes: a plain UVC webcam (default /dev/video2, the Razer Kiyo X).

The Orbbec Gemini 2 (its nodes are /dev/video4..9, colour = /dev/video8) is kept for depth and planning;
it is NOT used for the QR check. This class has the same read() / stop() shape as OrbbecCamera, so
QRScanner can use it directly: read() -> (bgr, None, received_ns) or None.
"""

from __future__ import annotations

import time

import cv2

from pathlib import Path

from suction_pick.settings.devices import NOT_QR_CAMERA, QR_CAMERA_INDEX, QR_CAMERA_NAME   # edit THERE

SYSFS = Path("/sys/class/video4linux")


def _video_nodes() -> list[tuple[int, str, bool]]:
    """[(number, name, is_capture_node)] of every /dev/video* (a camera has a capture node + a metadata node)."""
    out = []
    for d in SYSFS.glob("video[0-9]*"):
        try:
            out.append((int(d.name[5:]), (d / "name").read_text().strip(),
                        (d / "index").read_text().strip() == "0"))
        except (OSError, ValueError):
            continue
    return sorted(out)


def resolve_index(index: int = QR_CAMERA_INDEX, nodes=None) -> int:
    """The /dev/video number to open. index < 0 = find the QR webcam by name. A forced number that belongs to the
    Orbbec Gemini is refused: QR codes must NOT come from the depth camera."""
    nodes = _video_nodes() if nodes is None else nodes
    if index is None or int(index) < 0:
        for number, name, capture in nodes:
            if capture and QR_CAMERA_NAME.lower() in name.lower():
                return number
        raise RuntimeError(f"no camera with '{QR_CAMERA_NAME}' in its name found (plugged in? see "
                           "suction_pick/settings/devices.py). Cameras seen: "
                           + (", ".join(f"video{n}={nm}" for n, nm, cap in nodes if cap) or "none"))
    for number, name, _ in nodes:
        if number == int(index) and any(bad in name.lower() for bad in NOT_QR_CAMERA):
            print(f"[QR] /dev/video{index} is '{name}' = the depth camera, not the QR webcam (the numbers change "
                  f"when cameras are replugged): using the camera named '{QR_CAMERA_NAME}' instead")
            return resolve_index(-1, nodes)
    return int(index)


class QRCamera:
    def __init__(self, index: int = QR_CAMERA_INDEX, width: int = 1280, height: int = 720):
        self.index = resolve_index(index)
        self.cap = cv2.VideoCapture(self.index, cv2.CAP_V4L2)
        if not self.cap.isOpened() and index is not None and int(index) >= 0:
            self.cap.release()                      # the number is stale (cameras were replugged): find it by name
            try:
                auto = resolve_index(-1)
            except RuntimeError:
                auto = self.index
            if auto != self.index:
                print(f"[QR] /dev/video{self.index} cannot be opened; using /dev/video{auto} (found by name)")
                self.index = auto
            self.cap = cv2.VideoCapture(self.index, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError(f"QR camera: cannot open /dev/video{self.index} (is it plugged in, and not "
                               "in use by another program? list them with: v4l2-ctl --list-devices)")
        # MJPG gives full frame rate at 720p over USB; a QR code needs the resolution, not the colour depth
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)     # newest frame, not a queue of old ones

    def read(self):
        ok, bgr = self.cap.read()
        if not ok or bgr is None:
            return None
        return bgr, None, time.time_ns()

    def stop(self) -> None:
        self.cap.release()
