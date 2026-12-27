# Event-aware selective acceptance experiment

Nested recording folds prevent selector training and threshold fitting from using outer-test recording labels. This is retrospective benchmark development, with repeated identities possible. The event-opportunity loss is an incremental adaptation of selective-risk and soft-OR ideas; no first-ever claim is established.

| Condition / selector | Operating point | Coverage | Event hits / 30 | False prompts |
| --- | --- | ---: | ---: | ---: |
| clean / risk_only | training_calibrated | 79.0% | 17/30 | 1 |
| clean / risk_only | retrospective_rank_0.6 | 60.0% | 3/30 | 0 |
| clean / event_aware | training_calibrated | 76.1% | 30/30 | 7 |
| clean / event_aware | retrospective_rank_0.6 | 60.0% | 30/30 | 7 |
| clean / positive_window | training_calibrated | 78.1% | 30/30 | 7 |
| clean / positive_window | retrospective_rank_0.6 | 60.0% | 30/30 | 7 |
| clean / quality | training_calibrated | 87.0% | 30/30 | 7 |
| clean / quality | retrospective_rank_0.6 | 60.0% | 20/30 | 5 |
| clean / margin | training_calibrated | 73.0% | 27/30 | 0 |
| clean / margin | retrospective_rank_0.6 | 60.0% | 25/30 | 0 |
| clean / positive_override | training_calibrated | 71.3% | 30/30 | 7 |
| clean / positive_override | retrospective_rank_0.6 | 60.0% | 30/30 | 7 |
| dim / risk_only | training_calibrated | 47.2% | 16/30 | 4 |
| dim / risk_only | retrospective_rank_0.6 | 60.0% | 30/30 | 7 |
| dim / event_aware | training_calibrated | 49.9% | 30/30 | 8 |
| dim / event_aware | retrospective_rank_0.6 | 60.0% | 30/30 | 8 |
| dim / positive_window | training_calibrated | 50.1% | 30/30 | 8 |
| dim / positive_window | retrospective_rank_0.6 | 60.0% | 30/30 | 8 |
| dim / quality | training_calibrated | 51.3% | 30/30 | 8 |
| dim / quality | retrospective_rank_0.6 | 60.0% | 30/30 | 8 |
| dim / margin | training_calibrated | 44.9% | 21/30 | 3 |
| dim / margin | retrospective_rank_0.6 | 60.0% | 26/30 | 6 |
| dim / positive_override | training_calibrated | 44.9% | 30/30 | 8 |
| dim / positive_override | retrospective_rank_0.6 | 60.0% | 30/30 | 8 |
| occluded / risk_only | training_calibrated | 59.2% | 11/30 | 3 |
| occluded / risk_only | retrospective_rank_0.6 | 60.0% | 8/30 | 2 |
| occluded / event_aware | training_calibrated | 54.8% | 22/30 | 10 |
| occluded / event_aware | retrospective_rank_0.6 | 60.0% | 22/30 | 10 |
| occluded / positive_window | training_calibrated | 53.0% | 22/30 | 10 |
| occluded / positive_window | retrospective_rank_0.6 | 60.0% | 22/30 | 10 |
| occluded / quality | training_calibrated | 52.8% | 20/30 | 8 |
| occluded / quality | retrospective_rank_0.6 | 60.0% | 22/30 | 8 |
| occluded / margin | training_calibrated | 58.6% | 22/30 | 5 |
| occluded / margin | retrospective_rank_0.6 | 60.0% | 22/30 | 6 |
| occluded / positive_override | training_calibrated | 57.1% | 22/30 | 10 |
| occluded / positive_override | retrospective_rank_0.6 | 60.0% | 22/30 | 10 |
| outage / risk_only | training_calibrated | 59.6% | 14/30 | 1 |
| outage / risk_only | retrospective_rank_0.6 | 60.0% | 10/30 | 1 |
| outage / event_aware | training_calibrated | 53.6% | 25/30 | 9 |
| outage / event_aware | retrospective_rank_0.6 | 60.0% | 25/30 | 9 |
| outage / positive_window | training_calibrated | 54.6% | 25/30 | 9 |
| outage / positive_window | retrospective_rank_0.6 | 60.0% | 25/30 | 9 |
| outage / quality | training_calibrated | 55.9% | 23/30 | 9 |
| outage / quality | retrospective_rank_0.6 | 60.0% | 24/30 | 9 |
| outage / margin | training_calibrated | 56.7% | 21/30 | 1 |
| outage / margin | retrospective_rank_0.6 | 60.0% | 22/30 | 2 |
| outage / positive_override | training_calibrated | 56.7% | 25/30 | 9 |
| outage / positive_override | retrospective_rank_0.6 | 60.0% | 25/30 | 9 |

The positive-window and positive-override controls were added after the initial event-selector results, before any superiority conclusion. Hyperparameters were retained. Training-calibrated coverage varies on held-out data. Ranked coverage is explicitly retrospective and does not establish an online or clinical operating point.
