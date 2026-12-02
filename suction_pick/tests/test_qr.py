import unittest

import cv2
import numpy as np

from types import SimpleNamespace as NS
from suction_pick.robot.pick_qr import adaptive_plan, qr_sequence, turn_target
from suction_pick.vision.qr import detect_qr


def make_qr(text, size=300):
    img = cv2.QRCodeEncoder.create().encode(text)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_NEAREST)
    canvas = np.full((480, 640, 3), 200, np.uint8)
    canvas[90:90 + size, 170:170 + size] = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return canvas


class Detect(unittest.TestCase):
    def test_reads_code(self):
        self.assertEqual(detect_qr(make_qr("BOX-1234")), ["BOX-1234"])

    def test_blank(self):
        self.assertEqual(detect_qr(np.full((480, 640, 3), 128, np.uint8)), [])


class Sequence(unittest.TestCase):
    def run_seq(self, seen_at):
        calls = []
        scan = lambda label: (calls.append("scan " + label), ["X"] if label == seen_at else [])[1]
        res = qr_sequence(scan, lambda: calls.append("J6"), lambda: calls.append("J5"), say=lambda *_: None)
        return res, calls

    def test_found_at_once_no_joint_moves(self):
        res, calls = self.run_seq("after lift")
        self.assertEqual(res, (["X"], "lift"))
        self.assertNotIn("J6", calls); self.assertNotIn("J5", calls)

    def test_found_after_j6_no_tilt(self):
        res, calls = self.run_seq("after J6")
        self.assertEqual(res[1], "j6"); self.assertIn("J6", calls); self.assertNotIn("J5", calls)

    def test_found_after_j5(self):
        res, calls = self.run_seq("after J5")
        self.assertEqual(res[1], "j5"); self.assertEqual([c for c in calls if c in ("J6", "J5")], ["J6", "J5"])

    def test_never(self):
        res, _ = self.run_seq("nowhere")
        self.assertEqual(res, ([], None))


class Limits(unittest.TestCase):
    def test_flip(self):
        self.assertEqual(turn_target(100, 90, 170), 10)
        self.assertEqual(turn_target(0, 90, 170), 90)
        self.assertIsNone(turn_target(0, 400, 170))


class Adapt(unittest.TestCase):
    def args(self):
        return NS(level_tol=5.0, min_height=8.0, max_table_tilt=3.0)

    def run_plan(self, plan_fn, img=None):
        a, st = self.args(), {}
        out = adaptive_plan(plan_fn, a, st, say=lambda *_: None, qr_reader=lambda: ["BOX-7"])(
            np.zeros((4, 4, 3), np.uint8), None, None, None, None)
        return out, a, st

    def test_first_try_ok_keeps_strict(self):
        out, a, st = self.run_plan(lambda *x: ["g"])
        self.assertEqual((out, a.level_tol, a.max_table_tilt, st["qr"]), (["g"], 5.0, 3.0, ["BOX-7"]))

    def test_relaxes_after_tilt_abort(self):
        def plan(*x):
            if self.cur.max_table_tilt < 6:
                raise SystemExit("[ABORT] The table differs by 5.5 deg from the board")
            return ["g"]
        self.cur = self.args()
        a, st = self.cur, {}
        out = adaptive_plan(plan, a, st, say=lambda *_: None, qr_reader=lambda: [])(
            np.zeros((4, 4, 3), np.uint8), None, None, None, None)
        self.assertEqual(out, ["g"]); self.assertEqual(a.max_table_tilt, 6.0)

    def test_other_exit_not_swallowed(self):
        def plan(*x): raise SystemExit("[ABORT] something else")
        with self.assertRaises(SystemExit):
            self.run_plan(plan)

    def test_gives_up_and_never_exceeds_8(self):
        out, a, _ = self.run_plan(lambda *x: [])
        self.assertEqual(out, []); self.assertEqual(a.max_table_tilt, 8.0)
