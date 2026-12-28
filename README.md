# PAPER-1: RGB monitoring reliability research

Reproducible research code for **Equal Coverage, Unequal Missed Falls: Auditing RGB Monitoring and Human Pulse Estimation**.

This repository contains executed ML/DL benchmarks, derived predictions, exact rejection controls and human-video pulse baselines. It is an exploratory research implementation, not a validated healthcare product. The unfinished manuscript is maintained separately until author and submission details are finalized.

## Quick start: no dataset download or camera required

Use Python **3.12**. From this repository:

```bash
python -m venv .venv
```

Activate it with `.venv\Scripts\Activate.ps1` in PowerShell, or `source .venv/bin/activate` on macOS/Linux. Then:

```bash
python -m pip install -r requirements-test.txt
python run.py test
python run.py verify-results
python run.py release-check
```

The test suite contains 14 deterministic engineering checks. Result verification independently recomputes fall F1 and pulse MAE/RMSE/coverage, checks held-out recording assignments and nested selector separation, validates the matched rejection controls and checks the artifact hashes. These checks do not establish clinical accuracy or subject-independent generalization.

## What is implemented

| Component | Implementation |
| --- | --- |
| Fall baselines | MediaPipe body geometry; logistic regression, random forest and 32/16-unit MLP; five recording-separated folds. |
| Temporal deep learning | Causal CNN; availability indicators and missing-data augmentation in a 2x2 ablation. |
| Selective acceptance | Nested 3-inner/5-outer recording folds; risk-only, event-opportunity, pointwise-positive, quality, margin and positive-override controls. |
| Rejection audit | Exact scattered/circular/linear-block expectations, multiple rejection fractions and deadlines, plus a separate 200-seed replay. |
| Human pulse | Pretrained MediaPipe face regions; GREEN and simplified POS/CHROM projections, spectral and spatial policies, paired error decomposition. No pulse neural model is trained. |
| Optional demo | Explicitly launched webcam pulse prototype and an incident-state component. Live fall detection and emergency notification are not implemented. |

## Recorded results

- **57 UR recordings**, including 30 staged falls. Clean-window MLP F1: **0.866**. Subject identities are unverified; this is not a subject-separated result.
- At **44.3%** retained coverage and **5.20%** expected accepted-window error, scattered/circular rejection yields **28.25/27.16** expected event hits of 30 on fixed clean MLP scores.
- **33 AIVA human sessions**. POS-inspired recording-median MAE: **5.69 bpm**. Absolute video/reference alignment is unverified, so this is not instantaneous accuracy.
- On the same 24 spectral-gate-retained POS recordings: ungated/gated MAE **4.84/5.00 bpm**. The apparent full-cohort filtering gain is driven by case selection.
- The event-aware selector does **not** demonstrate an advantage over simple positive prioritization; the temporal CNN does not consistently outperform the MLP.

Fall and pulse datasets are independent. They do not validate synchronized post-fall pulse monitoring.

## Full benchmark setup

Install the full requirements in a Python 3.12 environment:

```bash
python -m pip install -r requirements.txt
```

For CPU-only PyTorch, install `torch==2.9.1` from the official CPU index first:

```bash
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Downloads are opt-in and may require several GB and substantial time. Read [data access and use](docs/DATA_ACCESS_AND_USE.md) before acquiring anything. The acquisition commands below access public provider endpoints; no API key is required.

### Fall pipeline

```bash
python outputs/webcam-research/implementation/acquire_ur_manifest.py --expanded
python run.py fall-benchmark
python run.py temporal-benchmark
python run.py selector-benchmark
python run.py rejection-replay
```

`fall-benchmark` uses `--published-cohort`: exactly the 57 recording IDs from the checked-in expanded fold manifest. Newly available videos do not silently change this cohort. The separate `--available` and `--full` options are exploratory alternatives. Do not compare their results as the same published experiment. Downloads can fail or be unavailable; the original availability exclusions are recorded.

### Human pulse pipeline

```bash
python outputs/webcam-research/implementation/acquire_aiva_rgb.py
python scripts/acquire_supporting.py face-model
python run.py pulse-benchmark
python scripts/acquire_supporting.py lgi-example
python run.py lgi-benchmark
```

The AIVA script acquires RGB, reference and session files under ignored `work/`. The archive's noncommercial restriction is followed despite conflicting landing-page metadata. Session metadata may contain personal information; keep it local. No raw imagery or session files are tracked here.

### Analyses and live prototype

```bash
python run.py reviewer-analysis
python run.py refine-analysis
python run.py live-pulse
```

`reviewer-analysis` needs only checked-in derived results. `refine-analysis` also needs the acquired AIVA session metadata to reproduce descriptive proxy-cluster intervals; it writes regenerated figures/results. `live-pulse` is the **only** listed task that opens a webcam. Press **Q** in its window to stop it. It neither diagnoses a condition nor implements live fall detection. No task runs automatically on import.

Re-running experiments or analyses can update artifacts and invalidate the release manifest. Preserve a clean checkout to compare with the published reference outputs. The full experiments are CPU-compatible; GPU execution is not required, and identical floating-point results across platforms are not guaranteed.

## Repository layout

```text
run.py                              Explicit task entry point
scripts/                            Independent checks and supporting acquisition
outputs/webcam-research/implementation/  Benchmark source and tests
outputs/webcam-research/results/     Derived reference outputs and provenance
docs/                               Protocols, limitations and result interpretation
work/                               Local downloads/caches; ignored by Git
.github/workflows/checks.yml         Windows/Linux engineering and result checks
```

The `outputs/webcam-research` layout is intentional: preserved experiment scripts resolve data and cache paths relative to this repository root. Run commands from the root rather than moving individual scripts.

See [research scope](docs/NOVELTY_REVIEW.md), [protocol](docs/UPGRADE_PROTOCOL.md), [human pulse results](docs/REAL_HUMAN_PULSE_RESULTS.md) and [data/source attribution](docs/DATA_ACCESS_AND_USE.md). Raw datasets, downloaded model assets, environments, credentials and manuscript author metadata are excluded. Source dataset restrictions are not replaced by a new project licence. The authors must select an explicit code licence before representing this as an unrestricted open-source release.

## Research transparency

ChatGPT/Codex assisted implementation, analysis/document preparation and manuscript drafting. Authors must independently review the work and comply with the selected venue's AI-assistance policy. This repository makes no claim of a certified plagiarism score, clinical validation or journal acceptance.

## Measured engineering efficiency update

The offline AIVA comparison now computes each regional/pooled pulse signal once and reuses it across reporting policies. A full cached replay reproduces all 1,323 window rows and 297 recording summaries byte-for-byte while reducing pulse-core calls by 66.7%. The measured local POS comparison stage falls from 270.7 ms to 92.1 ms; these component timings exclude decoding, face/pose extraction and pulse-window acquisition. They do not establish whole-system real-time performance or clinical efficiency.

See [the complete efficiency assessment](docs/EFFICIENCY_ASSESSMENT.md) and the [measurement JSON](outputs/webcam-research/results/efficiency/component_benchmarks.json). Reproduce after generating the original public-data caches with `python outputs/webcam-research/implementation/benchmark_efficiency.py`. This is a later engineering update; original scientific estimates and limitations are unchanged.

## Event-endpoint sensitivity

The [complete endpoint/onset diagnostic](docs/EVENT_ENDPOINT_SENSITIVITY.md) supplies all 480 settings, reproduces 96 original control cells and retains the timing-sensitive baseline counts. These are retrospective checks on the same recordings, not an independent validation cohort.

## Complete delivery ZIP with editable Word files

The complete manuscript bundle is maintained locally, separately from this public code repository. Use the reviewed Word files and an existing complete project ZIP:

```bash
python scripts/package_delivery.py --base path/to/PAPER-1-final-delivery.zip --word-dir path/to/word-editing --output path/to/PAPER-1-final-delivery-with-word.zip
```

The command includes both DOCX documents and their formatting/content checks. It verifies existing checksums, DOCX hashes and nested archives before replacing the output atomically. Repeated updates replace the Word folder and guide section without duplicating them. It does not upload manuscript contents or alter model results.

To refresh the bundled code too, first create a code archive from the intended commit and supply it with `--code-archive path/to/PAPER-1-code-release.zip --code-commit COMMIT_SHA`. Previous GitHub CI success is cleared when the code revision changes; check the new revision separately. Run the packaging regression checks with `python -m unittest discover -s scripts -p test_package_delivery.py -v`.
