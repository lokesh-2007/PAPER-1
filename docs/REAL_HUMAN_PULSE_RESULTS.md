# Real-human public pulse benchmark

AIVA: 33 completed RGB recording sessions. Primary endpoint: median optical BPM per recording versus median device BPM per recording. Absolute clocks are unverified. These are not instantaneous or beat-level error estimates. No pulse model was trained.

| Method / policy | Accepted records | Window coverage | MAE / RMSE (bpm) |
| --- | ---: | ---: | ---: |
| GREEN / unconditional | 33/33 | 99.3% | 15.52 / 24.41 |
| GREEN / spectral_0.35 | 27/33 | 43.5% | 12.66 / 20.84 |
| GREEN / spatial_consensus_8bpm | 21/33 | 23.8% | 12.66 / 21.52 |
| POS / unconditional | 33/33 | 99.3% | 5.69 / 9.41 |
| POS / spectral_0.35 | 24/33 | 40.8% | 5.00 / 8.95 |
| POS / spatial_consensus_8bpm | 15/33 | 16.3% | 6.67 / 16.88 |
| CHROM / unconditional | 33/33 | 99.3% | 6.08 / 9.61 |
| CHROM / spectral_0.35 | 20/33 | 28.6% | 5.45 / 10.04 |
| CHROM / spatial_consensus_8bpm | 7/33 | 8.2% | 2.30 / 2.45 |

Different gates retain different cases and time intervals. Lower conditional MAE is not paired evidence of improvement for the same population. Rejection may remove nearly all windows. Undefined errors are never substituted by zero.

Descriptive uncertainty files include record resampling and 23 metadata-signature proxy groups. These are not verified subject IDs. No raw birth dates or imagery are redistributed.

![AIVA results](../outputs/webcam-research/results/aiva/human_pulse_results.png)

## Separate author-aligned human example

LGI toolbox example: one recording, 1,996 face/PPG samples at 25 Hz, evaluated as three nonoverlapping 20-second segments. Supplied sample correspondence is used; original acquisition clocks are not independently certified. Reference rates are derived from finger-PPG spectra. Do not pool these segment errors with the AIVA recording-summary endpoint.

| Method / policy | Accepted segments | MAE / RMSE (bpm) |
| --- | ---: | ---: |
| GREEN / unconditional | 3/3 | 14.22 / 17.04 |
| GREEN / spectral_0.35 | 1/3 | 1.04 / 1.04 |
| GREEN / spatial_consensus_8bpm | 1/3 | 1.04 / 1.04 |
| POS / unconditional | 3/3 | 8.32 / 12.91 |
| POS / spectral_0.35 | 2/3 | 1.35 / 1.38 |
| POS / spatial_consensus_8bpm | 1/3 | 1.04 / 1.04 |
| CHROM / unconditional | 3/3 | 1.32 / 1.35 |
| CHROM / spectral_0.35 | 2/3 | 1.35 / 1.38 |
| CHROM / spatial_consensus_8bpm | 1/3 | 1.04 / 1.04 |

AIVA source: https://zenodo.org/records/14764535. LGI example source: https://github.com/partofthestars/PPGI-Toolbox. Raw data remain in work/public-data; only code and derived results accompany this report. The earlier SCAMPS result is synthetic and remains separate.
