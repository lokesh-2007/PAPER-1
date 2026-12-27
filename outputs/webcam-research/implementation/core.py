"""Research baselines. No clinical validation. NumPy is the only core dependency."""
from dataclasses import dataclass, asdict
from typing import Optional
import numpy as np


@dataclass
class PulseResult:
    bpm: Optional[float]
    status: str
    reason: str
    duration_s: float
    spectral_concentration: float = 0.0

    def as_dict(self):
        return asdict(self)


def estimate_pulse(timestamps, rgb, method="POS", min_seconds=15.0,
                   concentration_threshold=0.35, min_sampling_hz=15.0,
                   max_gap_seconds=0.15):
    """Estimate from timestamped mean facial RGB; caller must ensure a valid face ROI.

    Heuristic quality checks are uncalibrated. spectral_concentration is NOT a
    probability of correctness. Band limits are analysis settings, not clinical rules.
    Values beyond the configured band cannot be assessed by this baseline.
    """
    t, x = np.asarray(timestamps, float), np.asarray(rgb, float)
    duration = (float(t[-1] - t[0])
                if t.ndim == 1 and len(t) > 1 and np.isfinite(t[[0, -1]]).all()
                else 0.0)

    def reject(reason):
        return PulseResult(None, "unavailable", reason, duration)

    if method not in ("POS", "GREEN", "CHROM"):
        raise ValueError("method must be POS, GREEN or CHROM")
    if t.ndim != 1 or x.shape != (len(t), 3) or len(t) < 8:
        return reject("invalid_shape")
    if not np.all(np.isfinite(t)) or not np.all(np.isfinite(x)):
        return reject("nonfinite_input")
    dt = np.diff(t)
    if np.any(dt <= 0):
        return reject("timestamps_not_increasing")
    if duration < min_seconds:
        return reject("collecting_longer_window")
    fs = 1.0 / np.median(dt)
    if fs < min_sampling_hz - 1e-6 or fs <= 6 + 1e-6 or np.max(dt) > max(max_gap_seconds, 3 / fs):
        return reject("frame_loss_or_low_sampling_rate")
    if np.any(np.mean(x, axis=0) <= 1e-8):
        return reject("invalid_channel_mean")
    if np.max(np.std(x, axis=0)) < 1e-7:
        return reject("flat_signal")
    uniform_t = np.arange(t[0], t[-1] + 0.1 / fs, 1.0 / fs)
    x = np.column_stack([np.interp(uniform_t, t, x[:, k]) for k in range(3)])
    if method == "GREEN":
        signal = x[:, 1] / np.mean(x[:, 1]) - 1
    else:
        length = max(8, int(round(1.6 * fs)))
        signal, weight = np.zeros(len(x)), np.zeros(len(x))
        for end in range(length, len(x) + 1):
            start = end - length
            normalized = x[start:end] / np.mean(x[start:end], axis=0)
            if method == 'POS':
                s0 = normalized[:, 1] - normalized[:, 2]
                s1 = normalized[:, 1] + normalized[:, 2] - 2 * normalized[:, 0]
                h = s0 + np.std(s0) / max(np.std(s1), 1e-10) * s1
            else:
                s0 = 3 * normalized[:, 0] - 2 * normalized[:, 1]
                s1 = 1.5 * normalized[:, 0] + normalized[:, 1] - 1.5 * normalized[:, 2]
                h = s0 - np.std(s0) / max(np.std(s1), 1e-10) * s1
            signal[start:end] += h - np.mean(h)
            weight[start:end] += 1
        signal /= np.maximum(weight, 1)
    # Linear detrending, Hann taper, and a non-zero-padded periodogram.
    axis = np.linspace(-1, 1, len(signal))
    signal -= np.polyval(np.polyfit(axis, signal, 1), axis)
    power = np.abs(np.fft.rfft(signal * np.hanning(len(signal)))) ** 2
    freq = np.fft.rfftfreq(len(signal), 1 / fs)
    band = (freq >= 0.7) & (freq <= 3.0)
    if not band.any() or power[band].sum() < 1e-14:
        return reject("no_usable_band_energy")
    indices = np.flatnonzero(band)
    peak = int(indices[np.argmax(power[band])])
    concentration = float(power[(np.abs(freq - freq[peak]) <= 0.1) & band].sum()
                          / power[band].sum())
    if concentration < concentration_threshold:
        return PulseResult(None, "unavailable", "weak_spectral_concentration",
                           duration, concentration)
    return PulseResult(float(freq[peak] * 60), "estimate", "research_estimate",
                       duration, concentration)


class IncidentTracker:
    """Local simulated incidents. No network calls or emergency dispatch."""

    def __init__(self):
        self.incident_id = None
        self.counter = 0
        self.resolved = True

    def update(self, fall_candidate=False, coverage=True, response=None):
        if fall_candidate and self.resolved:
            self.counter += 1
            self.incident_id = f"test-{self.counter:04d}"
            self.resolved = False
        if response == "resolved" and self.incident_id:
            self.resolved = True
        # Sensor recovery and acknowledgement do not resolve an incident.
        return {"incident_id": self.incident_id, "open": not self.resolved,
                "coverage": bool(coverage), "response": response}


POSE_FEATURES = ["hip_drop_torso", "trunk_angle_change_deg", "post_change_motion"]


def pose_candidate(features, quality, quality_threshold=0.6):
    """Untrained engineering rule for replay, NOT a validated fall classifier.

    hip_drop_torso is positive downward displacement divided by torso length.
    The meaning and thresholds of post_change_motion require dataset calibration.
    """
    if not np.isfinite(quality) or quality < quality_threshold:
        return {"status": "unavailable", "reason": "insufficient_pose_quality"}
    values = np.asarray([features.get(k, np.nan) for k in POSE_FEATURES], float)
    if not np.all(np.isfinite(values)):
        return {"status": "unavailable", "reason": "missing_pose_features"}
    drop, angle, movement = values
    candidate = drop > 0.7 and abs(angle) > 35 and movement < 0.15
    return {"status": "possible_fall" if candidate else "no_event_flag",
            "reason": "uncalibrated_rule_baseline"}
