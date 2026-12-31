import tempfile
import unittest

from switch_lab import BASE, Lab, Machine, Transition
from world import Desk


class NeuralTests(unittest.TestCase):
    def test_forecast_without_action(self):
        lab = Lab(Machine(9, 5))
        for q in ("try A", "try B", "try C"):
            lab.ask(q)
        self.assertIn("light K", lab.ask("What if D?"))
        self.assertEqual(lab.machine.presses, 3)
        self.assertIn("D", lab.ask("Why"))
        lab.ask("Pause")
        lab.ask("Press D")
        self.assertEqual(lab.machine.presses, 3)
        self.assertIn("Target reached", lab.ask("Continue"))
        self.assertEqual(lab.machine.presses, 4)
        self.assertIn("predicted K, saw K", lab.ask("History"))

    def test_changed_target_and_machine(self):
        lab = Lab(Machine(10, 6))
        lab.ask("Continue")
        lab.ask("Goal J")
        lab.ask("Change machine")
        lab.ask("Continue")
        self.assertEqual(lab.last, 9)
        self.assertEqual(lab.revisions, 1)

    def test_declines_inconsistency(self):
        self.assertIsNone(Transition()({0: 0, 1: 1, 2: 4}, 3))

    def test_archive_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            d = Desk(folder)
            d.load([BASE / "Sample/X16_RULE_EVIDENCE.zip"])
            d.ask("Preview only")
            d.ask("Switch Lab")
            self.assertIn("Target reached", d.ask("Continue"))
            d.ask("Exit lab")
            self.assertIn("Preview complete", d.ask("Continue"))
            self.assertIsNone(d.report)

    def test_new_report(self):
        with tempfile.TemporaryDirectory() as folder:
            d = Desk(folder)
            d.load([BASE / "Sample/X16_RULE_EVIDENCE.zip"])
            self.assertIn("held slopes 704/704", d.ask("test predictor"))
            self.assertIsNone(d.report)
            d.ask("Write a report")
            self.assertIn("Local neural rerun", d.report.read_text(encoding="utf8"))


if __name__ == "__main__":
    unittest.main()
