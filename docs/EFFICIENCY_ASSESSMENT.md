# Efficiency assessment and implementation optimization

**Supported conclusion:** the offline comparison implementation now avoids repeated pulse extraction and reproduces all original numerical outputs. The simple MLP is a reasonable computational reference for this cohort. End-to-end real-time monitoring, medical benefit and overall cost efficiency are not established.

## Measured components

One Windows 11 CPU session; processor identifier AMD64 Family 25 Model 80, AuthenticAMD; 12 logical CPUs; native thread limit 2. Python 3.12.16, NumPy 2.3.5, scikit-learn 1.7.2. Five warm-up calls precede timing. Serialized pipeline bytes are a file representation, not peak RAM.

| Fall pipeline | Median ms | Sample p95 ms | Calls | Serialized bytes |
| --- | ---: | ---: | ---: | ---: |
| logistic | 0.609 | 0.737 | 60 | 2,926 |
| random_forest | 60.471 | 71.077 | 60 | 560,764 |
| mlp | 0.627 | 0.909 | 60 | 75,912 |

Classifiers were refitted once with the original settings on the 380 clean training windows of saved fold 0. Timings repeatedly evaluate one held-out 40-feature vector with batch size one, including imputation/scaling. No new accuracy experiment is inferred from this microbenchmark. Pose estimation, geometric aggregation, loading and startup are excluded. This is not a repeated-device or sustained-load study.

| Pulse method | Recompute median ms | Reuse median ms | Observed speed ratio |
| --- | ---: | ---: | ---: |
| GREEN | 9.21 | 3.10 | 2.97 |
| POS | 270.70 | 92.13 | 2.94 |
| CHROM | 273.55 | 97.81 | 2.80 |

The pulse timing uses the first cached public AIVA trace, cropped to its first 20 seconds, without selecting by reference error. Each measurement covers three regions plus their pooled estimate for one method. Previously those four estimates were recomputed for each of three reporting policies; the optimized path computes them once and reuses immutable results. Twelve timing calls follow five warm-ups for each path; legacy precedes reuse, so order/cache effects and shared-machine load can affect ratios. Ratios apply to this component only.

The complete cached 33-recording replay took 29.86 seconds. No whole-replay before/after wall-time ratio was measured. Core calls drop from 5,292 to 1,764 (66.7% fewer). All 1,323 window-estimate rows and 297 recording-summary rows are byte-identical to the original scientific outputs, checked before accepting the optimization. No raw videos, face landmarks or models were re-extracted for this check.

## Accuracy and availability tradeoffs

The MLP has the highest measured clean-window F1 among the three fixed tabular baselines (0.866), but is not best for every condition or false-prompt endpoint. Logistic regression has a comparable measured component latency; the forest has one fewer clean false prompt than the MLP. No universal Pareto dominance is claimed. POS-inspired extraction has the lowest AIVA summary MAE among the three unfiltered methods, while CHROM-inspired extraction is better in the separate one-record example. Running a larger model is not automatically beneficial, and adding quality gating can lose events or reduce availability.

## Limits on an efficient-solution claim

Pulse processing time must be distinguished from the 20-second analysis window and minimum 15-second valid-trace requirement. Gating is applied after extraction, so it does not by itself avoid that extraction cost. The implemented webcam demonstration remains pulse-only; no simultaneous body/face stream, notification delivery, battery/power, thermal behavior, peak RAM, hardware price, clinical benefit or healthcare cost saving has been validated. Unknown identity grouping and reference timing remain scientific limitations. A single fast component does not establish a safe, efficient emergency-response system.

## Reproduction

Run `python outputs/webcam-research/implementation/benchmark_efficiency.py` in the research checkout after acquiring the published cohorts and generating the UR pose and AIVA RGB caches. The script writes only benchmark/check outputs and verifies the optimized AIVA CSVs against the original scientific outputs. The optimized `benchmark_aiva.py`, benchmark source and complete measurement JSON accompany the package. These are later engineering refinements, distinct from the original scientific-release commit.

CSV portability note: the recorded local replay has raw-byte-identical outputs. For checkouts whose Git settings normalize LF/CRLF, the verification script also checks exact content after newline normalization and reports raw and canonical equality separately. This changes no pulse estimate or scientific metric.
