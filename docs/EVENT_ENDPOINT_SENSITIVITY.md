# Event endpoint and reference-onset sensitivity

This later diagnostic uses preserved predictions from the public scientific release. It tests the original positive-output event rule and a stricter rule also requiring a current positive posture label, at reference-onset shifts -1, -0.5, 0, 0.5 and 1 seconds. All three classifiers, four conditions and four deadlines are included at nominal 60% rejection.

All 480 settings are supplied: scattered-minus-circular expected detection is positive in 433 and ties in 47. Ninety-six original control cells reproduce the earlier exact results. For clean MLP at a ten-second deadline, the gap is 1.095-1.443 expected events, while baseline-detectable events vary from 24 to 30. The latter is an adverse timing-sensitivity finding and is retained.

The settings overlap and reuse recordings; they are not independent replications or significance tests. Predictions and posture labels stay fixed, so this does not correct unknown frame alignment or validate clinical onset. Positive posture still includes lying. Participant identity and external validation remain unresolved.

Run `python outputs/webcam-research/implementation/event_endpoint_sensitivity.py` using the included original prediction and exact-result CSV/JSON files. No video, model, camera or private participant metadata is required. The script writes only additional diagnostic outputs and checks the 96 original control cells.
