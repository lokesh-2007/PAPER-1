# Executed protocol and interpretation

This document records the settings in executed code; it is not a preregistration. Scripts and per-prediction outputs are the detailed record. No hyperparameters were changed after observing expanded outcomes.

## Fall experiment

The initial pilot uses UR camera-0 fall-01 through fall-10 and adl-01 through adl-10. The expanded experiment uses fall-01 through fall-30, adl-01 through adl-20, and adl-34 through adl-40. The other 13 attempted RGB downloads timed out. The expanded set includes the pilot, so these are not independent replications. Public RGB archives and per-recording timing CSVs were obtained from the official academic-use host; supplied depth-derived feature columns were never classifier inputs. SHA-256 manifests identify the local files, not independent author-supplied hash certification.

Pretrained MediaPipe Pose Landmarker Lite uses detection/presence/tracking thresholds 0.3, one pose, VIDEO mode, reset for each recording and condition. Every third RGB frame with an official posture label and timing entry is considered. Timestamp data are in milliseconds and converted to seconds. Body geometry uses normalized image coordinates with aspect correction. Ten measurements yield 40 mean/std/range/change window features. Causal windows are 1.5 seconds, updated every 0.5 seconds; windows need at least three labelled sampled frames. There are 165 assessed windows per condition in the pilot and 485 in the expansion.

Positive windows end in a falling or lying label within a fall recording. Other windows are negative. This operational target includes post-fall lying, rather than only the fall transition. Posture labels are transferred by camera-0 frame index from depth-frame annotation; exact alignment remains a limitation.

| Setting | Executed value |
| --- | --- |
| Split | StratifiedKFold, five folds, shuffle=True, random_state=42, recording as unit |
| Training data | Clean windows from training recordings only |
| Preprocessing | Median imputation fitted within each fold; scaling additionally for logistic/MLP |
| Logistic regression | C=1, balanced class weights, max_iter=1000, random_state=42 |
| Random forest | 200 trees, max_depth=6, min_samples_leaf=3, balanced class weights, random_state=42, n_jobs=2 |
| MLP | Hidden layers (32,16), default ReLU/Adam, alpha=0.1, max_iter=800, random_state=42 |
| Classification threshold | 0.5 for each model |
| Eligibility | At least half of sampled window frames have mean shoulder/hip visibility >=0.5 |
| Dim condition | Multiply RGB intensities by 0.15 and cast to uint8 |
| Occlusion | Black rectangle from 30-75% of width and 25-65% of height |
| Outage | Missing geometry with quality zero for timestamps 2 <= t < 4 seconds |
| Event hit | A positive accepted flag from onset to ten seconds after onset; at most one hit per fall recording |
| False prompt | Positive flag on a negative window, merged with a five-second refractory interval |
| Uncertainty | 1,000 paired recording-bootstrap draws for fixed MLP predictions, random seed 734 |

Rejected positive windows penalize overall F1 and event recall. Rejection is displayed as unavailable at application level; it is not a declaration of normal activity. Coverage is the fraction of assessed labelled windows eligible for output, not total recording or deployment uptime. Nonfall-window exposure sums 0.5 seconds per negative assessed window. It is 59 seconds in the pilot and 194.5 seconds in the expansion. It is insufficient for a stable hourly false-alert rate.

The same person may occur in multiple recordings across folds. Participant IDs were not established. Bootstrap intervals do not resolve that dependence or incorporate model-refitting uncertainty. No subject-independent or clinical performance claim is supported.

## Synthetic pulse experiment

The first four MAT entries in the official SCAMPS example archive were selected before predictions: P000009, P000010, P000008 and P000001. These are rendered synthetic faces, not human recordings. Each supplies 600 samples at 30 Hz. Mean RGB uses the fixed crop Xsub[:,60:180,35:175,:]; provided skin masks are not used. Channels are jointly scaled from 0-1 to 0-255 when needed.

The independent comparison rate is 60 divided by the median interval between peaks in the normalized d_ppg waveform. scipy.signal.find_peaks uses minimum distance nine samples and prominence 0.4. This is a rate derived from the synthetic reference waveform, not an independently measured clinical pulse.

GREEN and a simplified POS-inspired projection use at least 15 seconds, a 1.6-second overlapping projection for POS, linear detrending, a Hann taper and an unpadded periodogram. The selected analysis band is 0.7-3.0 Hz. A quality score measures power within +/-0.1 Hz of the selected peak relative to band power. The gate threshold is 0.35. It is not a calibrated confidence or a normal-pulse threshold. Timestamp gaps exceeding max(0.15 s, three sample intervals) are rejected under both policies.

Clean, artificial colour-noise and outage traces are evaluated. Noise adds independent RGB-trace Gaussian noise with standard deviation 2 on the 0-255 scale, using seed 2026. Outage removes samples for 7 <= t < 9 seconds. These are artificial software perturbations. When all estimates are rejected, accepted-case MAE is undefined, not zero. Equal clean errors reflect the same selected FFT bins and do not prove method equivalence.

No human pulse dataset, trained neural pulse estimator, synchronized fall/pulse test or live clinical operation has been evaluated. Code engineering checks use artificial arrays and test software behaviour only.
