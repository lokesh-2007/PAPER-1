# Proposed architecture and current implementation boundaries

```mermaid
flowchart TD
  A[Timestamped RGB webcam or public video] --> B[Separate frame buffers]
  B --> C[MediaPipe pose: offline benchmark implemented]
  B --> D[MediaPipe face ROIs: offline human benchmark]
  C --> E[Body features and pose quality]
  D --> F[RGB trace and facial quality]
  E --> G[Offline fall models: logistic, forest, MLP, temporal CNN]
  F --> H[Pulse: GREEN, POS-inspired, CHROM-inspired]
  G --> I[Task-specific eligibility]
  H --> J[Task-specific eligibility]
  I --> K[Proposed dashboard; simulated incident tracker implemented]
  J --> K
  K --> L[Timestamped output and explicit unavailable state]
```

Pulse is contextual only. Missing pulse never means absent pulse. No pulse output may cancel a fall incident. Both branches share a single camera and therefore share failures such as complete obstruction or disconnection. The eight engineering checks do not validate either healthcare task. Camera framing and face resolution are unresolved deployment constraints.

Executed comparisons include fixed pose eligibility, a four-variant temporal CNN ablation, matched-count temporal rejection, nested event-aware acceptance learning and separate real-human pulse benchmarks. The learned event penalty is compared against risk-only, pointwise-positive, input-quality, margin and positive-override controls. AIVA compares recording medians because absolute clocks are unverified; the separate LGI example uses supplied face/PPG sample correspondence. Shared versus independent task eligibility on synchronized recordings remains future work. No joint clinical-fusion result is claimed. The optional webcam module estimates pulse only; no integrated live application has been tested.
