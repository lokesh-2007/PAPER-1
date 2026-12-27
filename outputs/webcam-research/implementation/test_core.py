"""Deterministic engineering checks only; not dataset or medical validation."""
import unittest
import numpy as np
from core import estimate_pulse, pose_candidate, IncidentTracker


class CoreChecks(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(0, 20, 1 / 30)
        pulse = np.sin(2 * np.pi * 1.2 * self.t)
        self.rgb = np.column_stack([120 + 0.2 * pulse, 100 + pulse, 80 + 0.1 * pulse])

    def test_known_frequency(self):
        for method in ("POS", "GREEN", "CHROM"):
            result = estimate_pulse(self.t, self.rgb, method)
            self.assertEqual(result.status, "estimate")
            self.assertAlmostEqual(result.bpm, 72, delta=3.1)

    def test_low_rate_requires_explicit_configuration(self):
        t=np.arange(0,20,1/9)
        wave=np.sin(2*np.pi*1.2*t)
        rgb=np.column_stack([120+.2*wave,100+wave,80+.1*wave])
        self.assertIsNone(estimate_pulse(t,rgb).bpm)
        result=estimate_pulse(t,rgb,min_sampling_hz=7.5,max_gap_seconds=.5)
        self.assertAlmostEqual(result.bpm,72,delta=3.1)

    def test_nyquist_and_human_protocol_outage_rejected(self):
        t=np.arange(0,20,1/6)
        wave=np.sin(2*np.pi*1.2*t)
        rgb=np.column_stack([120+.2*wave,100+wave,80+.1*wave])
        self.assertIsNone(estimate_pulse(t,rgb,min_sampling_hz=5,max_gap_seconds=.5).bpm)
        keep=(self.t<7)|(self.t>=9)
        self.assertIsNone(estimate_pulse(self.t[keep],self.rgb[keep],min_sampling_hz=7.5,max_gap_seconds=.5).bpm)

    def test_flat_input_not_zero_pulse(self):
        result = estimate_pulse(self.t, np.ones_like(self.rgb) * 100)
        self.assertIsNone(result.bpm)
        self.assertEqual(result.status, "unavailable")

    def test_large_gap_is_unavailable(self):
        t = self.t.copy()
        t[300:] += 1
        self.assertEqual(estimate_pulse(t, self.rgb).reason, "frame_loss_or_low_sampling_rate")

    def test_short_window(self):
        self.assertIsNone(estimate_pulse(self.t[:90], self.rgb[:90]).bpm)

    def test_bad_timestamps(self):
        t = self.t.copy()
        t[10] = t[9]
        self.assertEqual(estimate_pulse(t, self.rgb).reason, "timestamps_not_increasing")

    def test_nonfinite_rejected(self):
        x = self.rgb.copy()
        x[0, 0] = np.nan
        self.assertIsNone(estimate_pulse(self.t, x).bpm)
        import json
        t = self.t.copy()
        t[-1] = np.nan
        result = estimate_pulse(t, self.rgb)
        self.assertIsNone(result.bpm)
        json.dumps(result.as_dict(), allow_nan=False)

    def test_outage_does_not_resolve_incident(self):
        tracker = IncidentTracker()
        initial = tracker.update(fall_candidate=True)
        for state in [tracker.update(coverage=False), tracker.update(coverage=True),
                      tracker.update(response="acknowledged")]:
            self.assertTrue(state["open"])
            self.assertEqual(state["incident_id"], initial["incident_id"])
        self.assertFalse(tracker.update(response="resolved")["open"])

    def test_low_quality_is_not_no_event(self):
        self.assertEqual(pose_candidate({}, 0.1)["status"], "unavailable")


if __name__ == "__main__":
    unittest.main(verbosity=2)
