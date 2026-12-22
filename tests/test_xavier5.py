import unittest

import numpy as np

from research.green.xavier5 import Tracker, estimate, render
from research.green.xavier5_trial import make


class StreamTests(unittest.TestCase):
    def test_resume_and_return(self):
        states, actions, phases = make(7201)
        tracker = Tracker()
        tracker.previous = states[0]
        events = []
        snapshots = []
        for i, a in enumerate(actions):
            if i == 675:
                clone = Tracker.restore(tracker.state())
            event = tracker.update(a, states[i + 1])
            events.append(event)
            if len(tracker.models) > len(snapshots):
                snapshots.append(tracker.models[-1].copy())
            if i >= 675:
                self.assertEqual(event, clone.update(a, states[i + 1]))
                self.assertEqual(tracker.active, clone.active)
                np.testing.assert_array_equal(tracker.table, clone.table)
        self.assertIn("repair", events)
        self.assertIn("recall", events[phases[-1][0] :])
        self.assertGreaterEqual((tracker.table == phases[0][2]).mean(), 0.98)
        self.assertEqual(len(tracker.history), 288)
        for x, y in zip(snapshots, tracker.models, strict=True):
            np.testing.assert_array_equal(x, y)

    def test_capacity(self):
        t = Tracker()
        t.LIMIT = 1
        states, actions, _ = make(7201)
        t.previous = states[0]
        events = [t.update(a, s) for a, s in zip(actions, states[1:], strict=True)]
        self.assertIn("full", events)
        self.assertEqual(len(t.models), 1)
        self.assertEqual(t.active, 0)
        np.testing.assert_array_equal(t.table, render(t.models[0]))

    def test_insufficient_and_corrupted(self):
        rows = [(s, a, s ^ (1 << a)) for a in range(8) for s in range(8)]
        self.assertIsNone(estimate(rows[:8], True))
        codes = estimate(rows, True)
        rows.extend((9, a, 232) for a in range(8))
        np.testing.assert_array_equal(codes, estimate(rows, True))

    def test_invalid(self):
        t = Tracker()
        with self.assertRaises(ValueError):
            t.update(0, 1)
        t.previous = 5
        for a, s in [(-1, 2), (8, 2), (0, 256), (2, -1)]:
            with self.assertRaises(ValueError):
                t.update(a, s)
        self.assertEqual(t.steps, 0)
        t.update(0, 1)
        with self.assertRaises(ValueError):
            Tracker.restore(dict(t.state(), previous=2))
