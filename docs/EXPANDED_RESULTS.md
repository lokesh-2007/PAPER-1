# Expanded public RGB fall experiment

Completed run: 57 recordings, 30 fall events; five-fold recording-grouped out-of-fold predictions. This is not subject-independent. All complete downloaded RGB/timestamp pairs available at run start were used. The initial 20-recording pilot is retained separately. Selection was by file availability, not model score.

| Model / condition | F1 no gate / gate | Gated coverage | Events detected no gate / gate | False prompts no gate / gate |
| --- | ---: | ---: | ---: | ---: |
| logistic / clean | 0.800 / 0.800 | 89.7% | 30/30 / 30/30 | 17 / 17 |
| logistic / dim | 0.760 / 0.755 | 54.6% | 30/30 / 30/30 | 13 / 13 |
| logistic / occluded | 0.609 / 0.633 | 57.9% | 22/30 / 22/30 | 14 / 12 |
| logistic / outage | 0.656 / 0.621 | 59.8% | 25/30 / 25/30 | 14 / 13 |
| random_forest / clean | 0.805 / 0.805 | 89.7% | 28/30 / 28/30 | 6 / 6 |
| random_forest / dim | 0.767 / 0.760 | 54.6% | 28/30 / 28/30 | 9 / 9 |
| random_forest / occluded | 0.586 / 0.598 | 57.9% | 22/30 / 22/30 | 12 / 10 |
| random_forest / outage | 0.675 / 0.616 | 59.8% | 24/30 / 23/30 | 6 / 6 |
| mlp / clean | 0.866 / 0.866 | 89.7% | 30/30 / 30/30 | 7 / 7 |
| mlp / dim | 0.806 / 0.800 | 54.6% | 30/30 / 30/30 | 8 / 8 |
| mlp / occluded | 0.637 / 0.659 | 57.9% | 22/30 / 22/30 | 10 / 8 |
| mlp / outage | 0.686 / 0.634 | 59.8% | 25/30 / 24/30 | 9 / 9 |

Evaluated nonfall-window exposure: 194.5 seconds. Per-hour false-prompt rates are unstable extrapolations from short selected clips, not home-deployment rates. Missing or rejected positive windows are counted as negatives for the reported overall F1, hence reduce recall; this is not F1 conditioned on acceptance. The positive class includes falling and subsequent lying states inside fall recordings. Events are matched from first labelled positive sample to 10 seconds after onset, with one hit per fall recording. False flags on negative windows are merged with a five-second refractory interval.

Bootstrap intervals use paired recording resampling and are descriptive. They do not account for repeated people across recordings or model-refitting uncertainty. Do not infer clinical significance or participant-level generalization. No hyperparameters were changed after examining expanded outcomes.

![Expanded fall results](../outputs/webcam-research/results/expanded/fall_quality_tradeoff.png)

The expanded acquisition attempted all 70 camera-0 RGB archives; 13 downloads timed out. The acquisition manifest records actual outcomes. Some downloaded recordings were not complete at the start of intermediate runs; only the final run count above is a result. No human pulse validation or joint fall/pulse evaluation is included here.
