"""Settings of the continuous pick loop: ONE place that the runner, the web page and the CLI share.

Deliberately light (no numpy / cv2 / robot SDK): the web server imports this without touching any
hardware. Every setting has a type, a safe range and a default; `validate()` is the only way
settings from the outside world (web form, JSON file, command line) get into the robot code, and it
REJECTS bad values instead of clamping them (a typo must not become a robot move).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

from suction_pick.settings.devices import QR_CAMERA_INDEX, SUCTION_MOTOR_DO
from suction_pick.settings.paths import DATA_DIR

MAX_HOLD_S = 5.0                                  # a parcel is never held at home longer than this
SAVED_FILE = DATA_DIR / "loop_params.json"      # last settings used from the web page


@dataclass(frozen=True)
class Spec:
    key: str
    label: str
    kind: str                # "float" | "int" | "bool"
    default: float | int | bool
    lo: float | None = None
    hi: float | None = None
    unit: str = ""
    group: str = ""
    help: str = ""


SPECS: tuple[Spec, ...] = (
    # ---- the loop ---------------------------------------------------------------------------
    Spec("redetect_bin", "Detect the bin every cycle", "bool", False, group="Loop",
         help="Measure the bin again before every pick. OFF by default: with boxes in the bin the measurement "
              "takes the box tops for the floor. Use the saved bin.json (measure it EMPTY: python run.py bin)."),
    Spec("bin_tolerance_mm", "Bin check tolerance", "float", 80.0, 0.0, 500.0, "mm", "Loop",
         help="If the detected bin is further than this from the saved one, the saved bin is used "
              "and a warning is shown (protects against a parcel being taken for the table). "
              "0 = trust the detection."),
    Spec("stop_when_empty", "Stop when no boxes are detected", "bool", True, group="Loop",
         help="A scan that finds no box ends the run with 'No boxes detected'. Off: wait idle_wait_s and scan again."),
    Spec("idle_wait_s", "Wait when the bin is empty", "float", 5.0, 0.5, 600.0, "s", "Loop",
         help="No parcel found: wait this long, then scan again (until you press Stop)."),
    Spec("pause_s", "Pause between cycles", "float", 0.0, 0.0, 600.0, "s", "Loop"),
    Spec("max_cycles", "Stop after this many picks", "int", 0, 0, 100000, "", "Loop",
         help="0 = never stop by itself."),
    Spec("boxes_per_scan", "Boxes picked per scan", "int", 4, 1, 20, "", "Loop",
         help="One scan of the bin numbers the boxes; this many are then picked one after the other WITHOUT a new "
              "scan, then the bin is scanned again. 1 = scan before every pick."),
    Spec("max_failures", "Stop after failed cycles in a row", "int", 3, 1, 100, "", "Loop",
         help="A failed cycle = no reachable grasp, no vacuum, ... (an empty bin is NOT a failure)."),
    # ---- the pick ---------------------------------------------------------------------------
    Spec("qr_scan_pose", "Move to the QR scan position after the pick", "bool", True, group="QR check",
         help="After the pick the arm goes to the taught QR scan position (settings/devices.py: QR_SCAN_JOINTS), "
              "clear of the side camera, and scans / turns J6 / tilts J5 from there."),
    Spec("qr_pretilt_pose", "Go to the pre-tilt position before the J5 tilt", "bool", True, group="QR check",
         help="If no code was found after the J6 turn, the arm first goes to the taught pre-tilt position "
              "(settings/devices.py: QR_PRE_TILT_JOINTS) and tilts J5 from there."),
    Spec("speed_factor", "Speed of all movements (x)", "float", 2.0, 0.5, 3.0, "x", "Pick",
         help="Multiplies the speed of every move (1 = the old speeds). No move is ever faster than 60 %."),
    Spec("release_time_s", "Release (blow-off) pulse", "float", 2.0, 0.0, 10.0, "s", "Pick",
         help="How long the release output (DO1) stays on to drop the parcel."),
    Spec("release_delay_s", "Pause between suction OFF and release ON", "float", 0.3, 0.0, 5.0, "s", "Pick"),
    Spec("seam_gap_mm", "One box per pick: seam tolerance", "float", 8.0, 2.0, 30.0, "mm", "Pick",
         help="The line between the cups must stay this close to graspable surface of ONE box. Lower it if the "
              "robot still grips two touching boxes."),
    Spec("level_tol_deg", "A box counts as tilted above", "float", 5.0, 1.0, 30.0, "deg", "Pick",
         help="Only for the TILTED / level labels on the image; does not stop a pick."),
    Spec("max_table_tilt_deg", "Safety: max table tilt vs calibration", "float", 3.0, 0.5, 8.0, "deg", "Pick",
         help="The robot refuses to move if the bin floor looks tilted more than this compared with the camera "
              "calibration (= the calibration is probably wrong). Raise it only if the floor really is tilted."),
    Spec("raise_mm", "Extra height before the QR scan / tilt", "float", 100.0, 0.0, 400.0, "mm", "Pick",
         help="After the lift the robot goes this much further straight up before it scans for the "
              "QR code and before J6 / J5 are turned. 0 = off."),
    Spec("motor_do", "Suction motor output (DO number, -1 = none)", "int", SUCTION_MOTOR_DO, -1, 15, "", "Pick",
         help="The pump / motor is switched ON when the run starts and stays ON between all cycles; OFF when the "
              "run ends cleanly. The gripper's own suction still switches on near the parcel and off at the release."),
    Spec("suction_always_on", "Also keep the GRIPPER suction on between cycles", "bool", False, group="Pick",
         help="Normally off: the gripper suction goes off at the release. Only for setups with a blow-off output "
              "that can drop the parcel while the suction is still on."),
    Spec("suction_start_mm", "Suction starts this far above the parcel", "float", 30.0, 0.0, 150.0, "mm", "Pick",
         help="The vacuum is switched on when the cups are this close to the parcel, not at the hover point. "
              "0 = at the hover point."),
    Spec("drop_pose", "Leave the parcel at the drop position", "bool", True, "Pick",
         help="After the QR search the arm goes home, then to the taught drop position (settings/devices.py: "
              "DROP_JOINTS), releases the parcel there and goes back home. Off = hold and release at home."),
    Spec("home_wait_s", "Hold the parcel at home", "float", 5.0, 0.0, MAX_HOLD_S, "s", "Pick",
         help="Seconds the parcel is held at the home pose before the vacuum is released."),
    Spec("arm_margin_mm", "Planned distance of the arm from the walls", "float", 20.0, 10.0, 100.0, "mm", "Pick",
         help="A grasp is only used if every part of the arm stays this far from the virtual walls on the whole "
              "route. The live wall monitor still stops the robot at 10 mm. Raise it for more safety, lower it if "
              "boxes near the walls are rejected ('arm would come .. mm from the cubicle')."),
    Spec("bin_height_mm", "Virtual bin wall height", "float", 210.0, 0.0, 500.0, "mm", "Pick"),
    # ---- the QR check -----------------------------------------------------------------------
    Spec("qr_enabled", "Look for a QR code", "bool", True, group="QR check"),
    Spec("qr_camera_index", "QR camera (-1 = find the Razer by name)", "int", QR_CAMERA_INDEX, -1, 31, "", "QR check",
         help="The webcam used only for the QR code. -1 = automatic: the camera named Razer. A number forces "
              "that /dev/video node (an Orbbec node is refused). The Orbbec Gemini 2 is never used for QR."),
    Spec("qr_j6_deg", "J6 turn if no code is seen", "float", 90.0, -180.0, 180.0, "deg", "QR check"),
    Spec("qr_j6_more_deg", "Further J6 turn if still no code", "float", 30.0, 0.0, 90.0, "deg", "QR check",
         help="After the J6 turn found no code, J6 turns this much MORE in the same direction and looks again, "
              "before the tilt. 0 = off."),
    Spec("qr_j5_deg", "Extra J5 tilt (only WITHOUT the pre-tilt position)", "float", 0.0, -170.0, 170.0, "deg",
         "QR check", help="Ignored while 'Go to the pre-tilt position' is on: the tilt is part of that taught position."),
    Spec("qr_timeout_s", "Look for a code at each pose", "float", 3.0, 0.5, 30.0, "s", "QR check"),
    Spec("qr_vel", "Speed of the J6 / J5 moves", "float", 15.0, 1.0, 40.0, "%", "QR check"),
)

BY_KEY = {s.key: s for s in SPECS}
DEFAULTS: dict = {s.key: s.default for s in SPECS}

# Settings -> attribute of the `pick` argparse namespace (suction_pick/app/cli.py).
ARGS_MAP = {
    "bin_height_mm": "bin_height",
    "arm_margin_mm": "arm_margin",
    "home_wait_s": "home_wait",
    "drop_pose": "drop_pose",
    "raise_mm": "qr_raise_mm",
    "suction_start_mm": "suction_start_mm",
    "qr_scan_pose": "qr_scan_pose",
    "speed_factor": "speed_factor",
    "release_time_s": "release_time",
    "release_delay_s": "release_delay",
    "seam_gap_mm": "seam_gap_mm",
    "level_tol_deg": "level_tol",
    "max_table_tilt_deg": "max_table_tilt",
    "qr_pretilt_pose": "qr_pretilt_pose",
    "suction_always_on": "keep_suction",
    "motor_do": "motor_do",
    "qr_j6_deg": "qr_j6_deg",
    "qr_j6_more_deg": "qr_j6_more_deg",
    "qr_j5_deg": "qr_j5_deg",
    "qr_timeout_s": "qr_timeout",
    "qr_vel": "qr_vel",
    "qr_camera_index": "qr_camera",
}


def _coerce(spec: Spec, value):
    if spec.kind == "bool":
        if not isinstance(value, bool):
            raise ValueError(f"{spec.key}: must be true or false")
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{spec.key}: must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{spec.key}: must be a finite number")
    if spec.kind == "int":
        if value != int(value):
            raise ValueError(f"{spec.key}: must be a whole number")
        value = int(value)
    else:
        value = float(value)
    if spec.lo is not None and value < spec.lo or spec.hi is not None and value > spec.hi:
        raise ValueError(f"{spec.key}: {value:g} is outside the allowed range {spec.lo:g} .. {spec.hi:g}"
                         f"{' ' + spec.unit if spec.unit else ''}")
    return value


def validate(values: dict | None) -> dict:
    """Complete, checked settings: defaults for what is missing, ValueError for anything wrong
    (unknown key, wrong type, out of range). One message lists every problem."""
    values = dict(values or {})
    unknown = sorted(set(values) - set(BY_KEY))
    errors = [f"unknown setting '{k}'" for k in unknown]
    out = dict(DEFAULTS)
    for key, spec in BY_KEY.items():
        if key in values:
            try:
                out[key] = _coerce(spec, values[key])
            except ValueError as exc:
                errors.append(str(exc))
    if errors:
        raise ValueError("; ".join(errors))
    return out


def apply_to_args(args, values: dict) -> None:
    """Copy the settings that the existing pick code reads from its argparse namespace."""
    for key, attr in ARGS_MAP.items():
        setattr(args, attr, values[key])


def schema() -> list[dict]:
    """What the web page needs to draw the settings form."""
    return [{"key": s.key, "label": s.label, "kind": s.kind, "default": s.default, "min": s.lo,
             "max": s.hi, "unit": s.unit, "group": s.group, "help": s.help} for s in SPECS]


def load_saved(path=SAVED_FILE) -> dict:
    """Settings saved by the last run (defaults if the file is missing or no longer valid)."""
    try:
        return validate(json.loads(path.read_text()))
    except (OSError, ValueError):
        return dict(DEFAULTS)


def save(values: dict, path=SAVED_FILE) -> None:
    path.write_text(json.dumps(validate(values), indent=2) + "\n")
