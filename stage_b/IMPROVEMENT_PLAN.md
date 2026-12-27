# Improvement plan — review of runs #001–#050 and related work (2026-12-06)

Code and results review; no new runs yet (data drives E:/F: were not mounted).

## A. Evaluation issue found: cross-domain traces are time-squeezed

`kd_framework/data.py::sample` fits every trace to 6000 samples with
`scipy.signal.resample(wave, 6000)`. For STEAD (already 6000 samples) this is a no-op.
For the other datasets it **changes the time scale instead of cropping a 60 s window**:

- INSTANCE traces are 12,000 samples (120 s) → squeezed 2× (effective 50 Hz).
- ETHZ and GEOFON traces have variable lengths and sampling rates → squeezed by varying factors.
- Pick errors are still converted at 10 ms/sample, so the reported ms are also mis-scaled.

Consequences:
- Cross-domain **pick MAE** numbers (FINDINGS §4, §7c, §10) are measured on distorted
  waveforms, for teacher and students alike. "Picking does not generalize, for the teacher
  too" may be partly an artifact; published benchmarks report usable EQTransformer picks on
  ETHZ/INSTANCE.
- Cross-domain **detection recall** comparisons (KD vs label-only) were made under the same
  distortion for all models, so the relative finding likely holds, but must be re-measured.
- STEAD results and K-NET (cropped/padded at 100 Hz in `knet.py`) are unaffected.

Fix: resample to 100 Hz by the dataset's sampling rate, then crop a 6000-sample window
containing the picks (P a few seconds after the window start), pad if shorter.
Then re-run `eval_multidomain` for teacher, #050, #049, #044, KD-100K and label-only.
Cost: evaluation only (~5 min per model).

## B. Training-recipe gaps (from the code)

| # | Gap | Evidence | Proposed change |
|---|---|---|---|
| 1 | Teacher's noise response is distilled | Teacher fires on ~50% of noise. Raw student false alarms @0.5 rose with teacher quality: 6% (#044) → 35% (#049) → 44% (#050) | Per-sample α: labels only (α=0) on noise traces, α=0.7 on events |
| 2 | No augmentation at all | STEAD P always sits 4–9 s into the trace; EQT-Live needed a 5 s stride (3/30 → 21/30 real events). EQTransformer itself was trained with shifts/noise | Random circular/time shift of the event, optional added noise; teacher curves computed on the augmented trace |
| 3 | Fixed LR, last-epoch checkpoint | #050: 3 epochs at 1e-4 improved almost everything | Cosine or step LR decay; keep best checkpoint by validation |
| 4 | Detection label ends at S+2 s | EQTransformer labels detection to the coda end; STEAD has `trace_coda_end_sample`. Hard label and teacher curve disagree | Use coda end when present |
| 5 | Events without an S pick get an all-zero detection label | `_detection_box` returns zeros if S is missing | Label from P when S is missing |

## C. Ideas from related work

- **XiaoNet (PNAS Nexus 2026, PhaseNet → 20K):**
  - Soft loss is BCE against teacher probabilities (ours: MSE). Cheap to test.
  - Data-efficiency study: KD vs from-scratch at 0.5–100% of the data (KD helps most with
    little data). We have 20K/100K/500K points already; a label-only 500K run would complete it.
  - Depthwise-separable convolutions for further size reduction.
  - ONNX/TensorRT export: 6.6 ms → 0.7 ms on a Raspberry Pi 5. We only tried TFLite.
  - They did not test cross-region generalization or false alarms (our differentiators).
- **LPPN-KD (GitHub, EQTransformer → 43K, P only):** adds feature distillation on projected
  intermediate layers. Relevant to our shared-trunk finding (§10b): matching trunk features
  may transfer the teacher's P representation directly. Higher implementation cost.

## D. Suggested order

1. Fix A and re-run cross-domain evaluation (minutes; affects headline numbers).
2. Analyse the 9 S misses >1 s of #050 (distance, SNR, S position, second peak) (minutes).
3. One combined fine-tune from #050: B1 + B2 + B3 (~5–8 h). Compare on held-out + corrected
   cross-domain + EQT-Live real events.
4. If it helps: full 500K run with the new recipe (~20 h), then α re-check / replicate.
5. Optional: BCE soft loss, ONNX export, label-only 500K baseline.
