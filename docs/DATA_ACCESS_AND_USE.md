# Data access, licences and exclusions

The repository distributes source code and derived research outputs, not the underlying videos, physiological files, personal session records or model checkpoints. Public availability does not remove provider restrictions. There is no blanket new licence covering third-party data.

| Resource | Official source | Used here / important terms |
| --- | --- | --- |
| UR Fall Detection | https://fenix.ur.edu.pl/~mkepski/ds/uf.html | 57 available camera-0 RGB recordings. Recorded CC BY-NC-SA 4.0 academic/noncommercial restrictions; verify provider terms. |
| AIVA v0.1 | https://zenodo.org/records/14764535 | 33 RGB sessions. Landing metadata and archive README conflict (CC BY versus CC BY-NC); follow the more restrictive noncommercial academic condition and resolve with the provider for other use. |
| PPGI toolbox example | https://github.com/partofthestars/PPGI-Toolbox | One author-supplied facial-image/finger-PPG demonstration; respect original repository/example terms. Not a population benchmark. |
| SCAMPS | https://github.com/danmcduff/scamps | Earlier four-case synthetic pilot, separate from human validation. Check official data terms. |
| MediaPipe models | https://ai.google.dev/edge/mediapipe/solutions/vision | Pretrained body/face landmarks; acquire official assets separately and preserve applicable terms. |

Checksums and original public URLs are in `outputs/webcam-research/results/provenance/`. AIVA archive member paths can reflect provider naming conventions; they are provenance identifiers, not participant identities verified by this project. Raw session metadata and birth dates are not redistributed. Do not upload local `work/` to a public service or commit it to Git.

Derived tables may retain public recording identifiers to support reproducibility; do not attempt to identify participants. Licence obligations and source attribution continue to apply to derivative outputs where applicable. This project does not grant new rights in any third-party resource.

## Acquisition and reconstruction

The fall acquisition script checks provider allowlists and expected SHA-256 values. It intentionally downloads the successful published resources rather than silently substituting different recordings. AIVA acquisition uses ordinary public HTTP byte ranges, ZIP sizes and CRC checks. Source server availability and mutable model `latest` URLs may change; checksum mismatch must be investigated rather than ignored.

Benchmark scripts recreate local pose/colour caches from the original source data. Those caches are not redistributed. Reference output tables can be independently checked without downloading source videos using `python run.py verify-results`.

## Publication restrictions

No code licence has been selected by the authors yet. Public repository access is not itself an unrestricted software licence. Do not claim MIT/Apache licensing, ethics approval, clinical readiness or permission for commercial data use on the basis of this release. The institution and submitting authors must settle those matters using the relevant policies and actual provider terms.
