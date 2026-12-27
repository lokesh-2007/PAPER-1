# Revised novelty assessment

## Supported contribution

The journal-style revision makes three research questions explicit, defines operational F1 and event opportunities, and separates a primary evaluation contribution from exploratory neural adaptations. Additional checks cover all 192 nonzero-rejection settings (146 positive differences, 46 ties, no negatives) and decompose the apparent POS spectral-gating change into within-retained and case-selection components. These are correlated, retrospective checks, not independent replications. See results/reviewer and JOURNAL_REVIEW_AND_REVISIONS.md.

The paper investigates two concrete failure mechanisms: temporal rejection dependence and pulse case-selection bias. Exact circular-block controls match retained counts and every window's rejection probability to scattered rejection. A formal event-opportunity acceptance penalty is tested with nested recording folds, and human pulse filters are compared on the same retained recordings. This is a testable empirical study rather than a fall-plus-pulse integration claim.

## What the new experiments show

At identical 44.3% retained coverage and identical 5.20% expected accepted-window error on clean MLP scores, exact expected event hits are 28.25/30 for scattered rejection versus 27.16/30 for circular-block rejection. Both have equal rejection marginals at every position. The previous non-wrapping block control has position bias and is now secondary. These are exact fixed-cohort mask expectations, not clinical population rates.

For POS pulse estimation, the apparent full-cohort MAE change from 5.69 to 5.00 bpm after spectral gating does not establish improvement. On the same 24 retained recordings, baseline MAE is 4.84 and gated MAE is 5.00 bpm; excluded records have 7.98 bpm baseline MAE. The paired comparison exposes case-selection effects. Clock alignment and metadata-proxy grouping limitations remain explicit.

The event-aware selector preserves more events than risk-only acceptance. However, the pointwise-positive and simple positive-override controls match its outage event hits. The current results therefore do not establish superiority of the event-product term over simpler positive prioritization. The temporal CNN and availability-channel ablation also do not outperform the original MLP. These findings must remain visible.

## Closest prior work and limits

- [SelectiveNet](https://proceedings.mlr.press/v97/geifman19a.html) already optimizes selective risk and coverage. Our small network is a separate adaptation, not a SelectiveNet reproduction or invention of rejection learning.
- [Selective-evaluation analysis](https://proceedings.neurips.cc/paper_files/paper/2024/hash/047c84ec50bd8ea29349b996fc64af4b-Abstract-Conference.html) already motivates task-aligned risk/coverage evaluation.
- [Structured temporal abstention](https://arxiv.org/abs/2602.04714) studies correlated multi-horizon decisions. Temporal structure itself is not new.
- [GRU-D](https://doi.org/10.1038/s41598-018-24271-9) already uses observation masks and elapsed-time information.
- [PhysQual](https://doi.org/10.1016/j.smhl.2026.100683) and [rPPG signal-quality research](https://doi.org/10.1038/s44328-024-00002-1) establish pulse-quality and rejection prior art.
- [StoneGAT](https://doi.org/10.1007/s12555-025-0546-z) and [pose-landmark fall detection](https://doi.org/10.3390/info17100976) establish confidence, geometry and occlusion-related fall methods.

Soft-OR/multiple-instance principles and event-level recall are established ideas. The proposed loss is a task-specific adaptation. The focused search does not establish first-ever status, patent novelty or exhaustive coverage of all literature.

## Defensible framing

Use: an empirical event-aware reliability study with a tested acceptance-loss hypothesis, explicit stronger controls, negative neural findings and separate human pulse reference tiers.

Do not claim: a novel pulse algorithm; a uniquely superior event selector; state-of-the-art or subject-independent fall detection; clinical safety; synchronized joint fall/pulse validation; reduced treatment cost.

For a strong method paper, the event-aware design needs a reproducible benefit over simple positive-priority controls on additional identity-separated data. The present package is stronger evidence for a preliminary empirical or software-evaluation paper; journal-level novelty is not certified.
