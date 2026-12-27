# Benchmark implementation

Start with the [repository setup and task guide](../../../README.md). Run commands from the repository root. The `outputs/webcam-research/implementation` layout is intentional and is required by the preserved experiment scripts.

The root `requirements.txt` pins the full experiment environment; `requirements-test.txt` supports the 14-check engineering suite. Public datasets and official model assets must be acquired separately under provider terms into ignored `work/`. The root guide documents each acquisition and benchmark command.

`python run.py fall-benchmark` freezes the saved 57-recording cohort. `python run.py verify-results` independently checks the reference results without source downloads or camera access. Full source-video reconstruction can take substantial time and does not imply verified subject independence or clinical validation.
