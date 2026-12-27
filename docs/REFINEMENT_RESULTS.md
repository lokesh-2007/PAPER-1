# Refined reliability analysis

Primary rejection controls now match retained counts AND every window's marginal rejection probability. Exact expectations remove Monte Carlo error. Circular wrapping is a dependence control, not a physical outage. The earlier linear-block analysis remains supplementary because it has position-dependent rejection marginals.

| Control, clean MLP at 44.3% coverage | Expected accepted error | Expected event hits / 30 |
| --- | ---: | ---: |
| Scattered | 5.20% | 28.25 |
| Circular block | 5.20% | 27.16 |
| Linear block (secondary) | 4.64% | 27.20 |

At a two-second deadline, baseline opportunities exist in all 30 falls and exact expected hits are 27.63 for scattered rejection versus 25.92 for the circular control.

These expectations are conditional on fixed recorded predictions. They are not population estimates or clinical sensitivity guarantees.

## Paired real-human pulse comparison

POS spectral gate: ungated full-cohort MAE is 5.69 bpm. On the same 24 retained records, baseline MAE is 4.84 and gated MAE is 5.00. Paired change is +0.17 bpm, with descriptive metadata-proxy cluster interval [-0.38, 0.65]. Baseline MAE on excluded records is 7.98 bpm.

This analysis does not support an accuracy improvement from the POS spectral gate on retained cases. Different time intervals may contribute to the medians, and absolute clocks remain unverified.

Unfiltered POS: median absolute error 3.55 bpm; 23/33 within 5 bpm; 30/33 within 10 bpm; maximum absolute error 29.47 bpm. These are recording-summary diagnostics, not device compliance.

![Exact controls](../outputs/webcam-research/results/refinement/exact_temporal_controls.png)

![Recording-summary differences](../outputs/webcam-research/results/refinement/record_summary_differences.png)
