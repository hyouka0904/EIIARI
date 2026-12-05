import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from mars_recovery.survey import Budget, RESERVE, collect


class SurveyTest(unittest.TestCase):
    def test_cumulative_budget_reserves_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            budget = Budget(root, 2 * RESERVE)
            self.assertTrue(budget.write(root / "existing.jpg", b"x" * 10_000))
            reopened = Budget(root, 2 * RESERVE)
            self.assertFalse(reopened.write(root / "rejected.jpg", b"x" * RESERVE))
            self.assertFalse((root / "rejected.jpg").exists())
            self.assertTrue(reopened.write(root / "summary.json", b"{}", closing=True))

    def test_collect_stops_at_first_odometry_failure(self):
        poses = iter([(0, 0, 0, True), (0, 0, 0, False)])
        camera = SimpleNamespace(read=object)
        odometry = SimpleNamespace(update=lambda frame: next(poses), inliers=12)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = collect(camera, odometry, lambda frame: b"jpeg", root,
                             Budget(root, 2 * RESERVE), 1, 0.5, 2)
            self.assertEqual(result, ("odometry_lost", 1))
            self.assertTrue((root / "00000.jpg").is_file())
            self.assertTrue((root / "00000.json").is_file())
