"""Synthetic-only accounting tests. Never opens the real TEST/VAL cohort."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/evaluation/baseline_support"))
from matching import match
from scoring import Scores

Q = [[0, 0], [20, 0], [20, 10], [0, 10]]
Q2 = [[40, 0], [60, 0], [60, 10], [40, 10]]


def truth(text="皖A12345", quad=None, color="blue"):
    return dict(text=text, quad=quad or Q, color=color)


def row(targets=None, source="ccpd"):
    return dict(truth=[truth()] if targets is None else targets, source=source)


def record(predictions=None, error=None, crops=None):
    return dict(predictions=predictions or [], error=error, crops=crops or [])


class Metrics(unittest.TestCase):
    def test_text_cannot_control_localization(self):
        targets = [truth("A"), truth("B", Q2)]
        outputs = [dict(text="B", quad=Q), dict(text="A", quad=Q2)]
        self.assertEqual([(p, t) for p, t, _ in match(outputs, targets)], [(0, 0), (1, 1)])
        s = Scores(False)
        s.add(row(targets), record(outputs))
        self.assertEqual(s.result()["overall"]["correct"], 0)

    def test_miss_extra_and_empty_outputs(self):
        s = Scores(False)
        s.add(row(), record([dict(text="", quad=Q), dict(text="extra", quad=Q2)]))
        r = s.result()
        self.assertEqual(r["overall"]["targets"], 1)
        self.assertEqual(r["overall"]["outputs"], 2)
        self.assertEqual(r["overall"]["precision"], 0)
        self.assertEqual(r["overall"]["scene_all_correct"], 0)
        self.assertEqual(r["by_color"]["unknown"]["outputs"], 1)
        self.assertIsNone(r["by_color"]["white"]["exact_match"])

    def test_failure_never_earns_exact_credit(self):
        s = Scores(False)
        s.add(row(), record([dict(text="皖A12345", quad=Q)], "failed"))
        self.assertEqual(s.result()["overall"]["correct"], 0)
        self.assertEqual(s.result()["overall"]["failures"], 1)

    def test_ocr_cer_empty_counts_deletions(self):
        s = Scores(True)
        s.add(row([truth("ABC")]), record(crops=[dict(text="", error="failed")]))
        self.assertEqual(s.result()["overall"]["cer"], 1)
        self.assertEqual(s.result()["overall"]["exact_match"], 0)

    def test_ocr_no_character_correction(self):
        s = Scores(True)
        s.add(row([truth("皖AO1234")]), record(crops=[dict(text="皖A01234", error=None)]))
        r = s.result()["overall"]
        self.assertEqual(r["correct"], 0)
        self.assertAlmostEqual(r["cer"], 1 / 7)

    def test_scene_negative_and_multiple_plates(self):
        s = Scores(False)
        s.add(row([]), record())
        s.add(
            row([truth("A"), truth("B", Q2, "yellow-single")]),
            record([dict(text="A", quad=Q), dict(text="B", quad=Q2)]),
        )
        r = s.result()
        self.assertEqual(r["overall"]["scene_all_correct"], 1)
        self.assertEqual(r["by_color"]["yellow"]["targets"], 1)
        self.assertEqual(r["overall"]["exact_match"], 1)


if __name__ == "__main__":
    unittest.main()
