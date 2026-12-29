# Key Findings — Compressing EQTransformer via Knowledge Distillation

Project 26-2-R-3 · Or Shterenshus & Shiraz Balmas
Distilled conclusions from 55 logged experiments (full details: `EXPERIMENT_LOG.md`).
All students were trained **only on STEAD**; every other dataset is a held-out test domain.

> **READ SECTION 0 FIRST (review of 2026-12-06/07).** A second audit found two more issues:
> cross-domain traces were time-squeezed by the loader, and STEAD lets models pick P from its
> position instead of from the waveform. Section 0 holds the corrected results and the current
> recommended model (**#055**, from-scratch run of the new recipe, §0g; decided 2026-12-10). It **supersedes**: every cross-domain *picking* number in §1, §4,
> §7c and §10; the STEAD "P 97% / 15 vs 22 ms" claims in §1, §7, §8 and §10d; and the reading
> of §10a–§10c ("corrected teacher costs P at 100K, 500K closes the gap"). Still valid: the
> October audit (§6b), the detection-generalization finding (re-measured, stronger), S-picking
> and false-alarm results, efficiency numbers, and student-vs-student ablations (§2, §5).
> Earlier (2026-10-07): test leakage, teacher channel order and stochastic teacher were fixed
> and the claim *"student beats teacher by 32% on S"* was retracted.

**Reference points used throughout:**
- **Teacher** = pretrained EQTransformer (original model), run deterministically with E,N,Z input:
  **373,495 params · 4.85 MB file (1.81 MB without optimizer state) · ~12 ms/trace (GPU)**
- **Screening scale** = STEAD 20K samples / 10 epochs (fast comparisons; run-to-run variance ±20 ms — see §6)
- **Full scale** = STEAD 100K / 20 epochs · **Final scale** = STEAD 500K / 12 epochs
- **Held-out test set** = 800 events + 800 noise traces drawn from the held-out pool (seed 999).
- 100 Hz → 10 ms = 1 sample.

---

## 0. December 2026 review: corrected evaluation and the shift-augmented models (#053, #055)

### 0a. Two further issues

| Issue | What happened | Fix |
|---|---|---|
| **Cross-domain traces time-squeezed** | `data.py` fitted any trace to 6000 samples with a resample, instead of resampling by sampling rate and cutting a 60 s window. Iquique was squeezed ~2.5×, ETHZ ~4×, INSTANCE 2×, GEOFON (mostly 20 Hz) mis-scaled; ms errors were mis-scaled too. STEAD and K-NET were unaffected. | Resample to 100 Hz by `trace_sampling_rate_hz`, cut a window with P 5–9 s in (`legacy_squeeze` reproduces the old loader). New script `scripts/eval_crossdomain.py`. |
| **STEAD position prior** | 80% of STEAD P labels sit exactly on a multiple of 100 samples. The pretrained EQTransformer puts 93% of its P picks on such positions; our students learned the same. P can be "picked" from position. | Test: `scripts/shift_robustness.py` rolls each held-out trace to an arbitrary position. Training: shift augmentation (below). |

Effect of the position prior, held-out STEAD, 800 events (`experiments/shift_robustness*.json`):

| Model | P ≤0.1 s, as stored | P ≤0.1 s, rolled | P median, rolled | S ≤0.1 s, rolled |
|---|---|---|---|---|
| Teacher (EQTransformer) | 97.2% | 64.8% | 60 ms | 80.2% |
| #050 (previous final) | 97.9% | 66.4% | 60 ms | 77.1% |
| #044 (pre-fix teacher) | 97.4% | 73.0% | 50 ms | 76.6% |
| Label-only (100K) | 90.4% | 55.8% | 80 ms | 72.1% |
| **#053 (shift-augmented, fine-tune)** | 96.8% | **94.0%** | **20 ms** | 80.2% |
| **#055 (shift-augmented, from scratch)** | 90.6% | 91.4% | **20 ms** | 80.6% |

The "97% of P picks within 0.1 s" figure is a property of STEAD's windowing, for the teacher
as well as for our students. S picking is not affected.

### 0b. Corrected cross-domain results

Correct windows, first 800 traces per dataset, detection threshold 0.3
(`experiments/crossdomain_fixed.json`, `crossdomain_flagship_shiftaug_500k.json`,
`crossdomain_flagship_shiftaug_scratch_500k.json`).

**Detection recall** (the headline finding, re-measured):

| Domain | Teacher | Label-only (100K) | KD, pre-fix teacher (100K) | #044 | #050 | **#053** | **#055** |
|---|---|---|---|---|---|---|---|
| Iquique 🇨🇱 | 100% | 98.4% | 99.8% | 100% | 100% | 100% | 100% |
| ETHZ 🇨🇭 | 100% | 95.5% | 99.7% | 99.9% | 99.9% | 99.9% | 99.9% |
| INSTANCE 🇮🇹 | 99.9% | 88.0% | 98.3% | 98.0% | 99.6% | 99.4% | 99.5% |
| GEOFON 🌍 (teleseismic) | 100% | **13.3%** | 62.7% | 53.9% | **95.5%** | 71.7% | 73.7% |
| K-NET 🇯🇵 | 100% | 99.4% | 100% | 100% | 100% | 100% | 100% |

Distillation transfers detection robustness: the label-only student loses 12% of events in
Italy and 87% of teleseismic events; distilled students keep 98–100% on regional data. On
teleseismic data the corrected teacher and the low-LR fine-tune matter (54% → 95.5%).

**P picks within 0.1 s** (S in brackets):

| Domain | Teacher | #050 | **#053** | **#055** | Label-only (100K) |
|---|---|---|---|---|---|
| Iquique | 21% (30%) | 21% (31%) | **49%** (30%) | **61%** (30%) | 59% (29%) |
| ETHZ | 36% (75%) | 34% (74%) | **77%** (74%) | **85%** (72%) | 81% (71%) |
| INSTANCE | 31% (54%) | 31% (54%) | **62%** (54%) | **69%** (52%) | 66% (53%) |
| GEOFON | 5% (33%) | 6% (11%) | 5% (11%) | 7% (22%) | 7% (11%) |

- Models that rely on the position prior (teacher, #044/#049/#050) pick P poorly on real
  continuous-style windows. #053 picks P at roughly twice the teacher's rate, #055 at two to three times.
- S picking: students equal the teacher on all regional datasets (#055 within 1–3 points; GEOFON S has only 9 labelled picks).
- Teleseismic GEOFON: no model picks P; the teacher is better on S.
- The label-only student also avoids the prior and picks P well, but misses events (table
  above). #053 and #055 combine both.

### 0c. What changes in earlier conclusions

- §10a/§10b: #046/#047 did not "lose P". They learned less of the position prior (39% of
  picks on round positions vs 86% for #050) and pick P far better abroad (ETHZ 82%).
- §10c/§10d: "500K closes the P gap" and "#050 beats the teacher on P (15 vs 22 ms)" describe
  the student learning the teacher's position prior, not better picking.
- The S-outlier weakness of #050 (9 of 800 beyond 1 s, S-MAE 127 ms) is largely gone in #053
  (S-MAE 97 ms as stored, 88 ms rolled; teacher 84 / 133 ms).

### 0d. The new recipe (#051–#054)

Changes to the framework: `data.augment_shift` (roll augmentation), `training.noise_labels_only`
(bool or per-branch), `training.lr_end` (cosine decay). All default to the old behaviour.

| Run | Recipe (all: fine-tune from #050, roll p=0.8, α [det 0.7, P 0.3, S 0.7], cosine LR) | P rolled ≤0.1 s | ETHZ P | GEOFON recall | INSTANCE recall | EQT-rule false alarms |
|---|---|---|---|---|---|---|
| #051 pilot A, 100K | noise traces: labels only on all branches | 91.8% | 78% | **14%** | 89.6% | 0.37% (raw 0.9%) |
| #052 pilot B, 100K | noise traces: labels only on P and S | 90.1% | 77% | 78% | 99.4% | 0.37% (raw 24%) |
| #054 pilot C, 100K | no noise gating | 89.9% | 77% | 83% | 99.4% | 0.88% (raw 24%) |
| **#053, 500K × 4 ep** | as pilot B | **94.0%** | 77% | 72% | 99.4% | 0.37% (raw 25%) |

Finding from pilot A: removing the teacher on noise traces removes the false alarms **and**
the cross-domain detection. The teacher's liberal detector is what carries detection
generalization; the two cannot be separated by dropping its noise response.

P learns mostly from labels (α_P = 0.3) because the teacher's own P curves follow the prior.

### 0e. #053 vs #050 vs teacher, and recommendation

| Metric | Teacher | #050 | **#053** |
|---|---|---|---|
| P ≤0.1 s, STEAD rolled | 64.8% | 66.4% | **94.0%** |
| P ≤0.1 s, regional cross-domain (Iquique / ETHZ / INSTANCE) | 21 / 36 / 31% | 21 / 34 / 31% | **49 / 77 / 62%** |
| S ≤0.1 s, STEAD rolled | 80.2% | 77.1% | 80.2% |
| S-MAE, STEAD as stored | **83.8** | 126.9 | 96.7 |
| Detection recall, regional | 100 / 100 / 99.9% | 100 / 99.9 / 99.6% | 100 / 99.9 / 99.4% |
| Detection recall, GEOFON teleseismic | **100%** | 95.5% | 71.7% |
| False alarms, EQT rule | 50.5% | **0.25%** | 0.37% |
| Best F1 (threshold sweep) | 0.804 | 0.998 | 0.9975 (recall 100%, FA 0.5%) |
| CPU latency | 12.5 ms | 7.1 ms | 7.3 ms |

*(Superseded 2026-12-10: the submitted model is now #055, the from-scratch run of this recipe — see §0g. The comparison below still holds for #053.)*

**Recommended submitted model (as of 2026-12-07): #053 `flagship_shiftaug_500k`**
(`experiments/flagship_shiftaug_500k/student_model.h5`). It picks P far better than both the
teacher and #050 wherever position cannot be used, matches the teacher on S, and keeps
detection on regional data. Its cost is teleseismic detection (72% vs 95.5% for #050), which
is outside EQTransformer's design scope and where no model picks phases. #050 remains the
better choice only if teleseismic detection matters.

### 0g. From-scratch run of the new recipe (#055, 2026-12-10)

`flagship_shiftaug_scratch_500k`: same recipe as #053 (roll p=0.8, α [0.7, 0.3, 0.7], noise
gating on P/S) but trained from random init, 500K × 12 epochs, cosine LR 1e-3 → 1e-5 (~20 h).
Question: do #053's results depend on starting from #050?

| Metric | Teacher | #050 | #053 (fine-tune) | **#055 (scratch)** |
|---|---|---|---|---|
| P ≤0.1 s, STEAD rolled | 64.6% | 66.4% | **94.0%** | 91.4% |
| P ≤0.1 s, STEAD as stored | 97.2% | 97.9% | 96.8% | 90.6% |
| P picks on round positions (as stored) | 93% | 86% | 40% | **19%** |
| P ≤0.1 s, Iquique / ETHZ / INSTANCE | 21 / 36 / 31% | 21 / 34 / 31% | 49 / 77 / 62% | **61 / 85 / 69%** |
| S ≤0.1 s, Iquique / ETHZ / INSTANCE | 30 / 75 / 54% | 31 / 74 / 54% | 31 / 74 / 54% | 30 / 72 / 52% |
| S-MAE, STEAD as stored / rolled | **84 / 133** | 127 / 135 | 97 / 89 | 128 / 101 |
| Detection, Iquique / ETHZ / INSTANCE | 100 / 100 / 99.9% | 100 / 99.9 / 99.6% | 100 / 99.9 / 99.4% | 100 / 99.9 / 99.5% |
| Detection, GEOFON | **100%** | 95.5% | 71.7% | 73.7% |
| False alarms, EQT rule (recall) | 50.5% (100%) | 0.25% (100%) | 0.37% (100%) | **0.25%** (99.6%) |
| Best F1 (threshold sweep) | 0.804 | 0.998 | 0.9975 | 0.9975 |
| Detection, K-NET | 100% | 100% | 100% | 100% |
| CPU latency (this run's benchmark) | 13.0 ms | — | — | 7.6 ms |

Files: `experiments/shift_robustness_flagship_shiftaug_scratch_500k.json`,
`crossdomain_flagship_shiftaug_scratch_500k.json`, `accuracy_…`, `eqt_style_detection_…`,
`threshold_sweep_…`.

**Reading:**
- **The recipe reproduces from scratch.** #053's gains do not depend on the #050 start: #055
  picks P position-independently (as-stored ≈ rolled) and is the best model on every regional
  dataset for P, above the label-only student (59 / 81 / 66%).
- **#055 learned the least of the position prior** (19% of picks on round positions vs 40% for
  #053, which inherited part of it from #050). That is why its as-stored STEAD P is lower.
- **The GEOFON drop belongs to the recipe**, not to the fine-tune: 73.7% from scratch vs 71.7%.
- **Cost:** more large S misses (S-MAE 128 vs 97 ms as stored; cross-domain S-MAE ETHZ 689 vs
  357, INSTANCE 1,171 vs 725 ms), while S within 0.1 s stays within 1–2 points of the teacher.
- Choice between #053 and #055 is a trade-off: #055 is a single clean training run with the
  best P everywhere; #053 has fewer gross S errors.

**Decision (2026-12-10): #055 is the submitted model**
(`experiments/flagship_shiftaug_scratch_500k/student_model.h5`). It reproduces in one run,
picks P best on every dataset where position cannot be used, matches the teacher on S within
0.1 s and keeps regional detection and the low false-alarm rate. Reported weaknesses:
teleseismic detection (74%) and a tail of large S errors.

### 0h. Where the misses are (2026-12-15)

`scripts/analyze_misses.py` → `experiments/miss_analysis.json`, plus
`miss_analysis_evalset.json` and `geofon_threshold_eqtrule.json` (same traces as the tables above).

**GEOFON (teleseismic, 798 events).** The 74% is a confidence effect, not missed signals:
- #055's detection peak on GEOFON events has median 0.40 (#050 0.53, teacher 0.96). Under the
  raw rule recall is 74% at threshold 0.3, **92% at 0.2 and 99.5% at 0.1**; 206 of #055's 210
  misses are caught by #050.
- Misses grow with distance (98% under 1,000 km → 66% beyond 6,000 km) and magnitude, not with
  SNR or P position. STEAD has no event beyond ~350 km, so this is the far end of the training
  domain.
- **No model picks phases on GEOFON.** P within 0.5 s: teacher 23%, #055 21%, #050 21%
  (ETHZ: 91 / 95 / 90%). The students' P curve is nearly flat there (median peak 0.0 vs
  teacher 0.29). Under EQT's own event rule (detection + a P or S pick ≥ 0.3) GEOFON recall is
  teacher 50%, #050 8%, #055 6%, at any detection threshold 0.1–0.5, while STEAD-noise false
  alarms stay 0.25% for both students and ~51% for the teacher.
- Reading: the raw-rule "74% vs 95%" overstates the difference between #055 and #050; at
  teleseismic distance neither student nor the teacher is a usable picker, and the students
  (trained to stay silent on noise) suppress output where they are unsure. A teleseismic use
  case would need teleseismic training data, not a different student.

**STEAD S tail (eval set of §0g, 800 events).** The S-MAE gap (#055 128 vs teacher 84 ms) sits in
2% of traces: errors > 0.5 s occur on 18 traces for #055 and 16 for the teacher (11 shared);
**without them both have S-MAE 68.7 ms**. The large misses are on farther events (median
86 km vs 41 km for the rest) and larger magnitudes, where S is emergent. The student's gross
misses are larger, not more frequent.

### 0i. Repeat of #055 (`flagship_shiftaug_scratch_500k_rep2`, 2026-12-17)

Same config as #055 (data seed 42, so the same held-out pool); weight init and batch order
unseeded. 12 epochs, final training loss 0.00334 in both runs, every epoch from 3 on within
0.00001. Student numbers, #055 → repeat:

| Test | #055 | Repeat |
|---|---|---|
| STEAD 800+800, F1 / false alarm (det ≥ 0.3) | 0.795 / 51.6% | 0.792 / 52.5% |
| STEAD P within 100 ms / S within 100 ms | 90.6% / 79.9% | 90.5% / 80.4% |
| STEAD P-MAE / S-MAE (as stored) | 62.7 / 127.9 ms | 44.3 / 99.0 ms |
| STEAD P-MAE / S-MAE (shifted traces) | 44.3 / 100.7 ms | 43.3 / 96.3 ms |
| EQT rule (det + P or S ≥ 0.3): recall / false alarm | 99.6% / 0.25% | 99.9% / 0.25% |
| Iquique P within 100 ms / ETHZ / InstanceCounts | 61.4 / 85.4 / 68.8% | 61.4 / 84.7 / 69.4% |
| **GEOFON detection recall (det ≥ 0.3)** | **73.7%** | **57.1%** |
| K-NET detection / mean peak | 100% / 0.996 | 100% / 0.996 |

- Everything except GEOFON detection reproduces within about one point. Pick success rates
  (within 100/500 ms) are the stable measure; MAE moves by tens of ms between runs because it is
  set by a handful of gross misses (§0h). #055's S-MAE of 127.9 ms is partly that run: the
  repeat gets 99.0 ms on the same 800 traces.
- GEOFON detection at threshold 0.3 is run-dependent (74% vs 57%). It sits on the low-confidence
  edge described in §0h, so small changes in the weights move many teleseismic events across the
  threshold. The claim "the student detects distant events" needs the threshold stated, and a
  single-run number there should not be quoted as the model's value.

### 0f. Open after this review

- GEOFON detection drops with the shift-augmented recipe even without noise gating (#054: 83%)
  and from scratch (#055: 74%). Analysed in §0h: lower detection confidence at teleseismic
  distance (92% at threshold 0.2); no model, teacher included, picks phases there.
- ~~#053 is a fine-tune of #050; a from-scratch run with the new recipe would be cleaner.~~ Done: #055 (§0g).
- Ablations (§2), α-sweep (§3), size sweep (§5) and §7d were run without shift augmentation;
  their P numbers include the position prior. S and detection comparisons are less affected.
- α was not re-swept with the new recipe.
- ~~Run-to-run variance of #055 unknown.~~ Done (§0i): reproduces except GEOFON detection at 0.3.
- Related work: XiaoNet (Xiao, Walter, Ogwari, PNAS Nexus 5(10), 2026) distils PhaseNet to 20K
  parameters and does not test cross-region generalization; it evaluates on STEAD as stored.

---

## 1. The Final Model

**Architecture: `flagship_v2` — 60,659 parameters (6.16× compression, −83.8%)**

```
Input (6000×3)
 → Encoder: 4 stages, filters [8,16,16,32], kernels [11,9,7,7]
 → Residual: 2 blocks × 32 filters
 → BiLSTM: 16 units
 → Attention: 1 head (16-dim)
 → 3 decoder branches → detector / picker_P / picker_S  (same I/O as teacher)
Training (#055): from scratch, corrected teacher, STEAD 500K / 12 epochs,
          KD α per branch [det 0.7, P 0.3, S 0.7], label σ=10,
          random roll of the trace (p=0.8) so arrivals land at arbitrary positions,
          on noise traces P and S learn from labels only,
          cosine learning rate 1e-3 → 1e-5
```

### Final model vs Teacher

The submitted model is **`flagship_shiftaug_scratch_500k` (#055)**
(`experiments/flagship_shiftaug_scratch_500k/student_model.h5`, decided 2026-12-10, §0g).
Teacher and student are measured on identical traces: 800 held-out STEAD events and 800
noise traces, plus the first 800 traces of each foreign dataset. "Rolled" = each STEAD trace
moved so that P lands at an arbitrary position (§0a); "as stored" keeps STEAD's own windowing,
where P mostly sits on whole-second marks.

| Metric | Teacher | Student #055 | Note |
|---|---|---|---|
| Parameters | 373,495 | 60,659 | **6.16× fewer** |
| File size (.h5, without optimizer state) | 1.81 MB | 0.39 MB | −78% (the published teacher file is 4.85 MB because it also stores optimizer state) |
| Inference — CPU | 13.0 ms/trace | 7.6 ms/trace | 1.7× faster |
| Inference — GPU (RTX 3090, batch 100) | 10.2 ms/trace | 1.5 ms/trace | 6.8× faster |
| Detection recall, STEAD (thr 0.3) | 100% | 100% | equal |
| **P within ±0.1 s, STEAD rolled** | 64.6% | **91.4%** | student far better |
| P median error / MAE, STEAD rolled | 60 / 168 ms | **20 / 44 ms** | |
| P within ±0.1 s, STEAD as stored | **97.2%** | 90.6% | teacher uses the position prior (93% of its picks on round positions; #055: 19%) |
| **P within ±0.1 s, Iquique / ETHZ / INSTANCE** | 21 / 36 / 31% | **61 / 85 / 69%** | 2–3× the teacher |
| S within ±0.1 s, STEAD rolled | 80.4% | 80.6% | equal |
| S within ±0.1 s, Iquique / ETHZ / INSTANCE | 30 / 75 / 54% | 30 / 72 / 52% | ≈ equal |
| S median error, STEAD as stored | 35 ms | **30 ms** | |
| S MAE, STEAD as stored / rolled | **84** / 133 ms | 128 / **101** ms | student has more gross S misses |
| Detection recall, Iquique / ETHZ / INSTANCE | 100 / 100 / 99.9% | 100 / 99.9 / 99.5% | ≈ equal |
| Detection recall, K-NET (Japan, unlabeled) | 100% | 100% | agreement MSE 0.060 |
| Detection recall, GEOFON (teleseismic) | **100%** | 73.7% | student's main weakness; run-dependent (repeat: 57.1%, §0i) |
| False events on noise, EQT event rule (§7e) | 50.5% | **0.25%** | recall 100% vs 99.6% |
| Best F1, threshold sweep (§9a) | 0.804 | **0.9975** | student thr 0.9: recall 100%, FA 0.5% |

**Teacher's training data (checked 2026-12-29).** The teacher was trained on STEAD by its authors. By
their published test list (SeisBench `split == "test"`), 724 of our 800 STEAD test events were outside
their test set, so the teacher had probably seen them. Repeated on 800 events and 800 noise traces held
out for both models (`scripts/eval_teacher_unseen.py`, `experiments/teacher_unseen.json`):

| Metric | Teacher | Student #055 |
|---|---|---|
| P within ±0.1 s, rolled | 64.4% | 91.1% |
| P within ±0.1 s, as stored | 97.1% | 90.9% |
| S within ±0.1 s, as stored | 77.9% | 80.1% |
| False events, event rule | 54.4% | 0.1% |

The conclusions do not change.

Files: `experiments/shift_robustness_flagship_shiftaug_scratch_500k.json`,
`crossdomain_flagship_shiftaug_scratch_500k.json`, `accuracy_flagship_shiftaug_scratch_500k.json`,
`eqt_style_detection_flagship_shiftaug_scratch_500k.json`, `threshold_sweep_flagship_shiftaug_scratch_500k.json`,
`knet_flagship_shiftaug_scratch_500k.json`; GPU latency from `flagship_shiftaug_scratch_500k/evaluation.json`.
The teacher's rolled numbers differ by ±0.2 points from §0a (separate evaluation run).

**Reading.** A 6.16× smaller model that picks P from the waveform rather than from its
position: wherever the arrival is not at STEAD's usual place, it picks P two to three times as
often within 0.1 s as the teacher. S picks are as often within 0.1 s as the teacher's, with a
tail of large misses that raises the mean. Regional detection matches the teacher and false
events on noise drop from 50% to 0.25%. Teleseismic detection (74%) is the cost of the
shift-augmented recipe (§0d, §0g) and lies outside EQTransformer's design scope.

Previous final models, kept for comparison: #050 (October; relies on the position prior,
§10d–§10e) and #053 (fine-tune of #050 with the new recipe, §0e).

---

## 2. Component-by-Component Verdicts (ablation results)

Screening baseline for comparison: student-90.8K at P=37.7 / S=517.8 ms.
(Validation-split MAE; students trained with the pre-fix teacher — see §11.)

### 🔴 Components that are CRITICAL (removal destroys performance)

| Removed | Params saved | P-MAE effect | S-MAE effect | Verdict |
|---|---|---|---|---|
| **BiLSTM** (16→0) | −6.3K (−7%) | 37.7→**1,320** (+3,400%) | 518→1,737 (+235%) | The single most critical component. Attention alone cannot replace recurrence. |
| **Width to ¼** ("tiny", 90.8K→23.2K) | −74% | 37.7→666 (+1,660%) | 518→2,556 (+394%) | Compression floor found: ¼-width collapses. ½-width (32 filters) is the limit. |

### 🟢 Components that are FREE or BENEFICIAL to remove

| Change | Params saved | P effect | S effect | Verdict |
|---|---|---|---|---|
| **Encoder 5→4 stages** | −23.7K (−26%) | 37.7→55.5 (mild) | 518→**88.6 (−83%!)** | Higher temporal resolution at the bottleneck dramatically sharpens S localization. |
| **Residual 3→2 blocks** (in winner arch) | −6.5K (−10%) | 37.0 (unchanged) | **91.4 (−16% vs winner)** | Free win; confirmed at full scale (61K beat 67K: P 45.3 vs 64.5). |
| **Attention removed** (5-stage encoder) | −1.1K | 37.2 (unchanged) | 523 (unchanged) | Free *in deep encoder* — **but see context-dependence below.** |

### 🟡 Context-dependent / trade-offs

| Change | Effect | Lesson |
|---|---|---|
| Attention in **shallow** (4-stage) encoder | With: P=35.9 / without: P=44.8 (−20% better with) | **Component value depends on context**: attention is redundant when the encoder is deep, valuable when it is shallow (compensates for lost depth). Kept in final model (costs only 1.1K params). |
| encoder_3 + res_2 combined (55K) | Screening P=39.4 good, but full-scale P=72.2 | Removing processing depth *everywhere* starves P. P needs a minimum "processing budget" somewhere. |
| 2 attention heads | S −17% but P +49% | S↔P trade-off, not a win. |
| Wider label σ (10→20) | S −10% but P +59% | Same trade-off. σ=10 is the P/S balance point. |
| Half LSTM (16→8) | P +60%, S +17% | Works but not worth 4K params. LSTM=16 is the saturation point (32 gains nothing). |

### The two governing principles discovered

1. **P needs processing depth, S needs temporal resolution.** P arrives into quiet noise and requires deep feature extraction; S arrives inside the coda and benefits most from a high-resolution bottleneck. Architecture changes trade one against the other.
2. **Component value is contextual.** Ablating components one-at-a-time is not enough — interactions matter (attention × encoder depth was discovered only by testing combinations).

---

## 3. Knowledge Distillation: proven contribution

Identical architecture + data + epochs; only the teacher signal differs.

| Scale | With KD (α=0.7) | No KD (α=0) | KD advantage |
|---|---|---|---|
| Screening (20K) | P=37.7 / S=518 | P=60.2 / S=565 | **P −37%, S −8%** |
| Full (100K), final arch | P≈26 (n=3 mean) / S≈101 | P=52.1 / S=107.6 | **P ~−50%, S −6%** |

**α-sweep (full curve):** 0.0 → P=60 · 0.3 → P=658 (unstable, reproduced twice) · **0.7 → P=38 (optimum)** · 0.9 → P=672 · 1.0 (pure KD) → P=1,302.
**Neither source alone suffices**: pure teacher-mimicry fails (soft curves alone lack localization sharpness), pure labels are mediocre. The 70/30 blend is a sharp optimum.

These students distilled from the pre-fix teacher, so the KD benefit was achieved *despite* a
weaker teacher signal; the α optimum has not been re-swept with the corrected teacher (§11).

---

## 4. 🏆 The headline finding: KD transfers *detection* generalization

Detection recall on domains **neither model ever saw** (students trained on US data only).
Same 61K architecture. The label-only student needs no teacher; distilled students are shown
with both teachers.

| Test domain | Label-only (100K) | Distilled, pre-fix teacher (100K) | Distilled, corrected teacher (100K, #046 / #047) | **Final model (500K, #050)** | Teacher |
|---|---|---|---|---|---|
| STEAD 🇺🇸 (in-domain, held-out) | 100% | 100% | 100% / 100% | 100% | 100% |
| Iquique 🇨🇱 (Chile) | 95.4% | 99.7% | 100% / 100% | 100% | 100% |
| **ETHZ 🇨🇭 (Switzerland)** | **78.5%** | 99.7% | 99.7% / 100% | **100%** | 100% |
| **GEOFON 🌍 (global/teleseismic)** | **73.3%** | 100% | 100% / 100% | **100%** | 100% |
| INSTANCE 🇮🇹 (Italy) | 87.3% | 99.0% | 99.8% / 99.6% | **100%** | 100% |
| K-NET 🇯🇵 (Japan, strong-motion) | 99.4% | 100% | 100% / 100% | 100% | 100% |

On K-NET the distilled students' detection curves track the teacher ~4× more closely than the
label-only student's (agreement MSE 0.060–0.068 vs 0.265).

**A label-only student overfits its training domain: it silently loses up to 27% of earthquakes
abroad. A distilled student inherits the teacher's detection robustness and detects
everywhere** — with either teacher, at 100K and at 500K. To our knowledge this has not been
shown before for seismic models — this is the project's core novel claim.

### Cross-domain picking (honest result)
KD's transfer is strongest for **detection**. Precise picking degrades sharply out-of-domain
**for the teacher too**; teleseismic GEOFON breaks every model (P errors of 10–23 s — out of
design scope). **Detection generalizes globally; picking only partly — for every model.**

| Domain (final model #050) | Teacher P / S (ms) | Student P / S (ms) |
|---|---|---|
| Iquique 🇨🇱 | 657 / 751 | **342 / 384** |
| ETHZ 🇨🇭 | **400 / 209** | 2,719 / 497 |
| GEOFON 🌍 | **9,533** / 223 | 23,650 / **222** |
| INSTANCE 🇮🇹 | 792 / 876 | 840 / **770** |
| **Macro-average** | **2,845** / 515 | 6,888 / **468** |

The student's S picking beats the teacher's on three of four foreign domains and on average
(468 vs 515 ms); it also picks P better on Chile and is close on Italy. The teacher picks P far
better on Switzerland and the teleseismic set. Distilling from the corrected teacher and
fine-tuning improved cross-domain S on every domain versus the pre-fix-teacher model (macro
680 → 559 → 468 ms, §10).

---

## 5. Model-size sweep at full scale (the U-curve)

| Model | Params | Compression | P-MAE | S-MAE |
|---|---|---|---|---|
| flagship_full (enc4+res3) | 67,123 | 5.6× | 64.5 | 106.7 |
| **flagship_v2 (enc4+res2)** | **60,659** | **6.16×** | **45.3** | **104.7** |
| flagship_v3 (enc3+res2) | 54,963 | 6.8× | 72.2 | 112.6 |
| (tiny, screening) | 23,195 | 16× | collapse | collapse |
| (enc_wide, screening) | 165,779 | 2.25× | no gain | no gain |

(Validation-split MAE, student vs student, pre-fix teacher.) 61K is the sweet spot: more
capacity buys nothing (enc_wide), less starts costing P (55K), much less collapses (23K).

---

## 6. Methodological lessons (worth reporting)

### 6a. Training & variance
1. **Run-to-run variance at screening scale is ±20 ms** (winner over 4 seeds: P = 58.9±20.2). Single screening runs can mislead — two apparent "collapses" (res_2, and separately a drive-failure run) were exposed as artifacts only by reruns. Final claims rest on full-scale runs and multi-seed means.
2. The α=0.3 instability **reproduced** across two runs — a real effect, not noise (conflicting gradients between weakly-mixed objectives).
3. Silent data-failure guard: a mid-run disk disconnect once produced a "perfect" loss of 1e-05 (model learned zeros). The loader now aborts loudly if >25% of a batch fails to load.
4. More epochs ≠ better: doubling epochs at fixed data gained nothing; **more data is what helps** (S: 518→105 ms going 20K→100K). With the corrected teacher, 500K data was also what closed the P gap seen at 100K (§10d).
5. **MAE is outlier-sensitive.** The same model scores S-MAE 84–177 ms on different STEAD slices, and a 1.4% tail of >1 s misses can double it (§1). "% within ±100 ms" and the median are far more stable and should be reported alongside MAE.

### 6b. Three pipeline issues found in the teacher evaluation
An audit of the teacher pipeline found three issues; all are fixed and every teacher number in
this file is post-fix.

| Issue | What happened | Fix | Effect on teacher |
|---|---|---|---|
| **Test leakage** | Some evaluation scripts sampled STEAD test traces from the training region. | All scripts use `data.test_indices()` = `order[510000:]` (755,657 traces, zero overlap). | Small (student F1 0.806 → 0.815). |
| **Channel order** | SeisBench serves Z,N,E; EQTransformer was trained on E,N,Z (channel 0 = E). The teacher saw its vertical and east channels swapped. | `load_teacher` wraps the model with a channel reversal. | **Large:** P-MAE 65 → 22 ms, S-MAE 163 → 84 ms. |
| **Stochastic teacher** | EQTransformer hard-codes `SpatialDropout1D(training=True)` (MC dropout), so its outputs differed on every call — also during distillation. | `load_teacher(deterministic=True)` sets dropout rates to 0. | Moderate: S-MAE 94 → 84 ms on top of the channel fix. |

Full four-way breakdown (held-out test set, `experiments/teacher_input_check.json`):

| Teacher variant | P-MAE | S-MAE | P ±100 ms | S ±100 ms |
|---|---|---|---|---|
| Z,N,E + stochastic (runs #001–#045) | 64.7 | 163.4 | 95.5% | 67.5% |
| Z,N,E + deterministic | 35.8 | 162.4 | 96.6% | 67.9% |
| E,N,Z + stochastic | 21.2 | 94.0 | 97.5% | 79.1% |
| **E,N,Z + deterministic (corrected)** | **22.1** | **83.8** | **97.2%** | **80.6%** |

EQTransformer's own pipeline also demeans and band-pass filters 1–45 Hz; applying that filter
made no measurable difference on STEAD (`experiments/filter_check.json`).

**Lesson:** a teacher must be validated against its *published* performance before being used
as a reference. Here, a degraded teacher made the student look better than it is (the
retracted "−32% S" claim). Distillation still worked from the degraded teacher — which is
itself evidence of KD's robustness — but the comparison against it was not fair, and
retraining from the corrected teacher improved the student (§10).

---

## 7. Final 500K model, accuracy metrics, and cross-domain

The winning architecture (61K) trained on **500,000 STEAD samples / 12 epochs** with the
corrected teacher (#049), then fine-tuned for 3 epochs at a 10× lower learning rate (#050,
`experiments/flagship_final_500k_finetune/student_model.h5`). This was the submitted model
until December; §7 reports its October measurements. The STEAD P numbers here include the
position prior (§0a), and §7c uses the pre-fix loader (§0b). The current model is #055 (§1).

### 7a. Data-scaling curve (why 500K was worth it)
Validation-split MAE (each run's own validation split):

| Train size | Teacher used | P-MAE | S-MAE | Notes |
|---|---|---|---|---|
| 20K (screening) | pre-fix | 37.7 (±20 across seeds) | 518 | high variance |
| 100K (full) | pre-fix | 45.3 / 9.6 / 23.3 (mean 26) | ~101 | reliable |
| 500K (#044) | pre-fix | 40.2 | 104.9 | stable |
| 100K (#046 / #047) | corrected | 61.2 / 71.1 | 76.7 / 85.9 | P weak (§10) |
| 500K (#049) | corrected | 12.4 | 96.4 | teacher on same split: 14.9 / 96.7 |
| **500K + fine-tune (#050, final)** | corrected | **10.2** | **96.0** | lr 1e-3 → 1e-4 |

More **data** drives the big gain; with the corrected teacher the data effect is larger (at
100K it costs P accuracy, at 500K it reaches teacher parity). A short low-learning-rate
fine-tune then adds a further improvement. On the held-out test set the final model scores
P 15.2 / S 126.9 ms (S median 30 ms).

### 7b. Percentage accuracy metrics (detection + pick success)
Held-out balanced set: 800 events / 800 noise traces, detection threshold 0.3
(`experiments/accuracy_flagship_final_500k_finetune.json`).

| Metric | Student (61K, #050) | Teacher |
|---|---|---|
| Detection recall | 100% | 100% |
| Precision | 0.653 | 0.653 |
| **F1** | 0.790 | 0.790 |
| False-alarm rate @thr=0.3 | 0.531 | 0.531 |
| P picks within ±0.1 s / ±0.5 s | **97.9% / 99.2%** | 97.2% / 98.9% |
| S picks within ±0.1 s / ±0.5 s | 80.1% / 97.4% | 80.5% / 98.0% |
| **CPU latency** | **7.1 ms/trace** | 11.9 ms/trace (−40%) |

#055 on the same set (`experiments/accuracy_flagship_shiftaug_scratch_500k.json`): recall 100%,
precision 0.660, F1 0.795, false alarms @0.3 0.516, P within ±0.1 / ±0.5 s 90.6% / 98.8%
(as stored; 91.4% rolled), S within ±0.1 / ±0.5 s 79.9% / 97.8%, CPU 7.6 vs 13.0 ms (teacher).

At threshold 0.3 both models produce many detections on noise; the difference opens up as the
threshold rises (§9a, §7e).

### 7c. Cross-domain of the final model (student, held-out domains)
| Domain | Detection recall | P-MAE | S-MAE |
|---|---|---|---|
| STEAD 🇺🇸 (in-domain, held-out) | 100% | 27.0 | 135.2 |
| Iquique 🇨🇱 | 100% | 342 | 384 |
| ETHZ 🇨🇭 | 100% | 2,719 | 497 |
| GEOFON 🌍 | 100% | 23,650 | 222 |
| INSTANCE 🇮🇹 | 100% | 840 | 770 |
| K-NET 🇯🇵 | 100% (det-only) | — | — |

(STEAD row: first 800 held-out traces including noise, so it differs from §7b; teacher on the
same slice: P 27.8 / S 144.2.) Confirms the headline finding at final scale: **detection
generalizes globally (100% on every domain); precise picking degrades out of domain — for the
teacher as well.** K-NET teacher–student detection agreement MSE: 0.060.

### 7d. Architecture vs learning (teacher-scale KD)
To separate *architecture size* from *learning method*, a **teacher-scale** model
(333,299 params — 7-stage encoder, 5×64 residual, BiLSTM-32, the closest our builder gets
to the original 373K) was trained with the **same** KD recipe (α=0.7, STEAD 100K/20ep):

| Model | Params | P-MAE | S-MAE | Detection |
|---|---|---|---|---|
| Teacher-scale + KD | 333,299 | 45.4 | 116.6 | 100% |
| 61K student + KD (#044) | **60,659** | **40.2** | **104.9** | 100% |

**A 5.5× larger model, trained identically, is no better — in fact marginally worse.**
The task saturates around ~60K parameters for this training recipe: extra capacity is not the
bottleneck. (Both trained from the pre-fix teacher; validation-split MAE — see §11.)

### 7e. False alarms under EQTransformer's own event rule
A "max of the detection curve ≥ threshold" metric could be unfair to EQTransformer, whose own
picker post-processes the curves. We re-scored the held-out set with EQT's logic
(`EqT_utils.picker`: detection segment ≥10 samples, then P/S peaks inside it;
`experiments/eqt_style_detection_flagship_final_500k_finetune.json`), detection threshold
0.5, P/S threshold 0.3:

| Event rule | Teacher false alarms | Student false alarms | Teacher recall | Student recall |
|---|---|---|---|---|
| Detection segment ≥10 samples | 53.1% | 43.9% | 100% | 100% |
| + at least one P or S pick (EQT picker) | 50.5% | **0.25%** | 100% | 100% |
| + both P and S picks | 28.8% | **0.13%** | 94.6% | 95.4% |

The teacher's noise detections are long and sustained (median ~1,900 samples above 0.5),
and come with phase picks, so EQT's own post-processing does not remove them. This matches the
EQTransformer documentation, which describes the original model as optimized to minimize false
negatives and suited to settings where false positives are not a concern. **The student keeps
the teacher's recall while producing almost no false events once a phase pick is required**:
its noise detections are brief and rarely carry a P or S pick. The corrected teacher passes on
more of its raw noise response than the pre-fix one did (raw segments 35–44% for #049/#050 vs
6% for #044), but after EQT's pick requirement all three students sit at 0.13–0.25% (1–2 of
800 noise traces). (The authors' separate "conservative"
model, tuned for fewer false positives, was not evaluated.)

**#055** under the same rules (`experiments/eqt_style_detection_flagship_shiftaug_scratch_500k.json`):
detection segment ≥10 samples 31.1%; + P or S pick (EQT rule) **0.25%**, recall 99.6%;
+ both P and S 0%, recall 96.4% (teacher 94.6%).

---

## 8. One-paragraph summary (thesis-ready)

> We compressed EQTransformer from 373,495 to 60,659 parameters (6.16×, −84%) via
> response-based knowledge distillation, yielding 6.8× faster GPU inference and 1.7× faster
> CPU inference. Two audits of the evaluation pipeline found a teacher channel-order mismatch,
> a stochastic teacher, a test-set leak, time-squeezed cross-domain traces, and a position
> shortcut in STEAD: 80% of its P labels sit on whole-second marks, and the original
> EQTransformer puts 93% of its P picks there, so "97% of P picks within 0.1 s" drops to 65%
> once arrivals are moved. Trained from scratch with random time shifts, per-branch distillation
> weights and label-only P/S targets on noise, the final student picks 91% of P arrivals within
> 0.1 s at arbitrary positions and 61 / 85 / 69% on unseen Chilean, Swiss and Italian data,
> against 21 / 36 / 31% for the teacher, while matching the teacher's share of S picks within
> 0.1 s. Distillation transfers the teacher's detection robustness: the distilled student
> detects 99.5–100% of events in unseen regions (Chile, Switzerland, Italy, Japan), an otherwise identical label-only student only
> 88–98% (13% for teleseismic events), and it produces 0.25% false events on noise versus 50.5%
> for the teacher under EQTransformer's own event rule. Its weaknesses are teleseismic
> detection (74%) and a tail of large S errors. Ablations show the BiLSTM and half-width filters
> are critical, a 4-stage encoder sharply improves S picking, and a teacher-scale student
> trained identically is no better.

---

## 9. Threshold sweep & quantization (edge-deployment closeout)
### 9a. Detection threshold sweep (precision/recall trade-off)
Held-out balanced set (`experiments/threshold_sweep_flagship_final_500k_finetune.json`).

| thr | Student P | Student R | Student F1 | Student FA | Teacher F1 | Teacher FA |
|---|---|---|---|---|---|---|
| 0.1 | 0.653 | 1.0 | 0.790 | 0.533 | 0.790 | 0.531 |
| 0.3 | 0.653 | 1.0 | 0.790 | 0.531 | 0.790 | 0.531 |
| 0.4 | 0.654 | 1.0 | 0.791 | 0.529 | 0.790 | 0.531 |
| 0.5 | 0.687 | 1.0 | 0.815 | 0.455 | 0.790 | 0.531 |
| 0.6 | 0.9852 | 1.0 | 0.9926 | 0.015 | 0.791 | 0.529 |
| 0.7 | 0.9913 | 0.9988 | 0.9950 | 0.0088 | 0.792 | 0.525 |
| 0.8 | 0.9963 | 0.9988 | 0.9975 | 0.0037 | 0.795 | 0.515 |
| 0.9 | 0.9975 | 0.9988 | **0.9981** | 0.0025 | **0.804** | 0.486 |

**Best operating points:** student thr=0.9 → F1 0.9981, recall 99.88%, false-alarm 0.25%;
thr=0.6 keeps recall at 100% with false-alarm 1.5%. Teacher thr=0.9 → F1 0.804,
false-alarm 48.6%. The teacher's noise detections sit near probability 1.0, so no threshold separates them;
the student's are lower-confidence and vanish above 0.6.

**#055** (`experiments/threshold_sweep_flagship_shiftaug_scratch_500k.json`): thr 0.9 → F1 0.9975,
recall 100%, false alarms 0.5%; thr 0.6 → recall 100%, false alarms 1.6%; thr 0.5 → false
alarms 33%. Same shape as #050.

### 9b. Post-training quantization (honest result)
The final model is already tiny — **0.39 MB / 60,659 params**. TFLite quantization was
attempted for extra edge compression (held-out slice,
`experiments/quantization_flagship_final_500k_finetune.json`):

| Precision | Size (MB) | P-MAE | S-MAE | Detection |
|---|---|---|---|---|
| Keras .h5 (baseline) | 0.39 | — | — | — |
| TFLite fp32 | 2.31 | 26.4 | 170.5 | 100% |
| TFLite fp16 | 2.21 | 26.4 | 170.5 | 100% |
| TFLite int8 (dynamic) | 2.15 | 26.5 | 170.3 | 100% |

**Accuracy is fully preserved at every precision** (MAE varies ≤0.2 ms between variants; the
absolute S value reflects this slice's outliers, see §6a.5). However, **size reduction is
minimal (~7% int8)** because the accuracy-critical BiLSTM forces TFLite's Select-TF (Flex)
path, which keeps the recurrent layer in float32 and adds runtime overhead (hence the TFLite
files exceed the compact .h5). **Takeaway:** the same LSTM that is most critical to accuracy
(§2) is also what resists quantization — but the architectural compression (6.16×, 0.39 MB)
already makes the model edge-ready, so quantization is unnecessary here rather than beneficial.

---

## 10. Retraining with the corrected teacher (#046–#050)

### 10a. At 100K: S improves, P drops (#046 + replicate #047)
`flagship_v2_res2_fixedteacher` (#046) and its replicate `_rep2` (#047) — identical to
`flagship_v2_res2` (#039: 61K, α=0.7, STEAD 100K/20ep, data seed 42); the only change is the
corrected teacher's soft labels. #047 uses the same data with an independent weight init.
Held-out set as in §7b; cross-domain as in §4.

| Metric | Teacher | #039 (old teacher) | #046 (corrected) | #047 (corrected) |
|---|---|---|---|---|
| S-pick MAE (held-out) | 83.8 | 122.2 | 105.2 | **100.8** |
| S picks within ±100 ms | 80.5% | 77.4% | **80.5%** | 79.2% |
| P-pick MAE (held-out) | 22.1 | **32.3** | 52.2 | 46.2 |
| P picks within ±100 ms | 97.2% | **97.1%** | 89.8% | 89.2% |
| F1 @0.3 | 0.790 | **0.811** | 0.794 | 0.798 |
| Raw false alarms @0.5 | 53.1% | **5.0%** | 25.6% | 28.1% |
| False alarms, EQT rule (§7e) | 50.4% | **0.25%** | 0.88% | **0.25%** |
| Cross-domain S-MAE (macro, 4 domains) | 515 | 990 | 507 | **400** |
| Cross-domain P-MAE (macro, 4 domains) | 2,845 | **6,030** | 7,746 | 7,176 |
| Cross-domain detection recall | 100% | 99.0–100% | 99.7–100% | 99.6–100% |
| K-NET detection agreement MSE | — | 0.068 | **0.061** | 0.066 |

**Reading (two independent runs agree):**
- **S-picking clearly benefits.** Held-out S reaches the teacher's ±100 ms rate, and
  cross-domain S-MAE drops from 990 to 400–507 ms — at or below the teacher (515 ms; Chile:
  231 vs 751 ms for #047). The degraded teacher was holding the student back on S.
- **P-picking is consistently worse** (89–90% within ±100 ms vs 97%), in both runs — a real
  effect of the corrected teacher at this data scale, not init variance.
- **A better teacher transfers more of its noise response.** Raw noise detections rose
  5% → 26–28%; under EQT's own event rule they stay ≤0.9% (teacher: 50%).

**P diagnosis** (`scripts/diagnose_p.py`, `experiments/diagnose_p*.json`, 800 held-out events):

| | Teacher | #039 | #046 | #047 |
|---|---|---|---|---|
| Bad P picks (>100 ms) | 22 | 23 | 82 | 86 |
| Median signed error (all picks) | 0 | 0 | 0 | 0 |
| Bad picks that are early | 41% | 30% | 56% | 51% |
| Bad picks landing on the S arrival | 0% | 0% | 0% | 0% |
| Bad picks with ≥2 peaks | 36% | 17% | 2% | 0% |
| Median error of bad picks | 300 ms | 290 ms | 190 ms | 200 ms |
| Median P-curve value at true P (bad picks) | 0.44 | 0.40 | 0.39 | 0.39 |
| Curve width (samples ≥ half max) | 21 | 22 | 23 | 23 |

Not a systematic shift, not P/S confusion, not a double-peak artifact of the argmax metric,
and the curve shape matches the labels. On ~10% of events the student's single P peak lands
~200 ms off the true P, with the true P on its shoulder: a genuine localization error on a
subset of events, which the teacher does not make.

### 10b. Per-branch α test (#048): the P-branch KD weight is *not* the cause
Hypothesis: the confident corrected-teacher P curves dominate the P branch at 70% KD weight.
Test: `training.alpha` now accepts a per-branch list; #048 uses α = [det 0.7, **P 0.3**,
S 0.7] (P learns 70% from ground truth), otherwise identical to #046.

| Metric | #039 (old teacher) | #046 / #047 (α 0.7) | **#048 (α [0.7, 0.3, 0.7])** | Teacher |
|---|---|---|---|---|
| P picks within ±100 ms | **97.1%** | 89.8% / 89.2% | 90.0% | 97.2% |
| P-pick MAE | **32.3** | 52.2 / 46.2 | 48.7 | 22.1 |
| S picks within ±100 ms | 77.4% | 80.5% / 79.2% | **80.4%** | 80.5% |
| S-pick MAE | 122.2 | 105.2 / 100.8 | 119.9 | 83.8 |
| False alarms, EQT rule | 0.25% | 0.88% / 0.25% | 0.25% | 50.4% |
| Cross-domain S-MAE (macro) | 990 | 507 / 400 | 427 | 515 |
| Cross-domain P-MAE (macro) | **6,030** | 7,746 / 7,176 | 7,710 | 2,845 |

P did not recover (90.0%). Even when the P branch learns mostly from labels, the corrected
teacher still costs ~7 points of P accuracy at 100K, so the effect does not run through the
P-branch loss. The likely path is the **shared trunk** (encoder + BiLSTM + attention feed all
three decoders): distilling the corrected teacher's detection and S curves shapes the shared
features in a way that helps S and, with limited data, costs P.

**Methodological takeaway:** in a multi-task student, KD on one output can affect another
output through shared layers. Re-weighting the loss per branch does not isolate them.

### 10c. At 500K: the P gap closes (#049 vs #044)
Same architecture, data, epochs and α; only the teacher differs. Held-out set as in §7b.

| Metric | Teacher | #044 (old teacher) | **#049 (corrected teacher)** |
|---|---|---|---|
| P-pick MAE | 22.1 | 22.3 | 22.4 |
| P picks within ±100 ms | 97.2% | 97.4% | 97.1% |
| S-pick median error | 35 ms | 40 ms | **30 ms** |
| S picks within ±100 ms | 80.5% | 80.2% | 79.9% |
| S-pick MAE | **83.8** | 95.1 | 149.6 |
| S-MAE excluding errors >1 s | 81.7 | 80.9 | **78.0** |
| S picks off by >1 s (of 800) | 1 | 3 | 11 |
| F1 @0.3 | 0.790 | **0.815** | 0.793 |
| Best F1 (threshold sweep) | 0.804 | **0.9994** | 0.998 |
| Raw false alarms @0.5 | 53.1% | **6.3%** | 35.0% |
| False alarms, EQT rule (§7e) | 50.4% | 0.13% | 0.13% |
| Cross-domain S-MAE (macro) | 515 | 680 | **559** |
| Cross-domain P-MAE (macro) | 2,845 | 7,611 | **6,966** |
| Cross-domain detection recall | 100% | 99.0–100% | **99.8–100%** |
| K-NET detection agreement MSE | — | 0.072 | **0.062** |

Per domain (student P / S MAE, ms): Iquique 383 / 538 (#044: 244 / 612) · ETHZ 3,180 / 518
(4,923 / 586) · GEOFON 23,107 / 259 (23,945 / 301) · INSTANCE 1,195 / 921 (1,333 / 1,220).

**Reading:**
- **The P gap seen at 100K (§10a, §10b) disappears at 500K.** #049 picks P at teacher parity.
  The corrected teacher's P cost was a data-limited effect, not a fundamental one.
- **Typical S picks are the best of any model** (median 30 ms, below the teacher's 35 ms), and
  cross-domain S improves on #044 in all four domains; cross-domain P improves in three of
  four (Chile is the exception).
- **The S-MAE regression comes from a few gross outliers:** 11 of 800 S picks miss by >1 s and
  account for 48% of #049's total S error. Excluding them, #049 has the lowest S error of all.
- **Raw noise detections are higher** (35% vs 6% at 0.5): the better teacher transfers more of
  its noise response. Under EQT's own event rule both students are at 0.13%.

### 10d. Low-learning-rate fine-tune (#050)
#049's loss was still falling in its last epochs (a plateau, then a drop at epochs 9–10) under
a fixed learning rate of 1e-3. #050 starts from #049's weights (`training.init_from`, verified
to reproduce #049's outputs exactly) and trains 3 more epochs on the same data at 1e-4.
Loss: 0.00256 → 0.00251.

| Metric (held-out) | Teacher | #049 | **#050 (fine-tuned)** |
|---|---|---|---|
| P-pick MAE | 22.1 | 22.4 | **15.2** |
| P picks within ±100 ms | 97.2% | 97.1% | **97.9%** |
| P picks off by >1 s | 2 | 4 | **1** |
| S-pick median error | 35 ms | **30 ms** | **30 ms** |
| S picks within ±100 ms | **80.6%** | 79.9% | 80.1% |
| S-pick MAE | **83.8** | 149.6 | 126.9 |
| S-MAE excluding errors >1 s | 81.7 | 78.0 | **75.1** |
| S picks off by >1 s (of 800) | **1** | 11 | 9 |
| Best F1 (threshold sweep) | 0.804 | 0.9981 | 0.9981 |
| False alarms, EQT rule | 50.5% | **0.13%** | 0.25% |
| Cross-domain S-MAE (macro) | 515 | 559 | **468** |
| Cross-domain P-MAE (macro) | **2,845** | 6,966 | 6,888 |
| Cross-domain detection recall | 100% | 99.8–100% | **100%** |
| K-NET detection agreement MSE | — | 0.062 | **0.060** |

Validation split: P 12.4 → 10.2, S 96.4 → 96.0 (teacher 14.9 / 96.7).
Outlier counts: `experiments/diagnose_outliers_finetune.json`.

**Reading:** the fine-tune improves nearly everything. P picking moves clearly past the
teacher, typical S picks improve further, and cross-domain S drops below the teacher (468 vs
515 ms) with gains on all four domains (Iquique S 538 → 384, INSTANCE P 1,195 → 840).
Gross S misses fall only slightly (11 → 9), so that tail remains the model's main weakness.
EQT-rule false alarms go from 1 to 2 of 800 noise traces — within noise.

### 10e. Decision (2026-10-25)
*(Superseded in December: see §0e and §0g; #055 is now the submitted model.)*

**#050 is the submitted model.** It is distilled from a correctly configured teacher (#049)
and fine-tuned; it beats the teacher on P, matches it on typical S picks, beats it on
cross-domain S, and detects 100% on every domain. #044 (pre-fix teacher), #049 (before the
fine-tune) and the 100K runs (#046–#048) are reported as the analysis of how teacher quality,
data scale and training schedule interact.

---

## 11. Which results still rest on the pre-fix teacher

| Result | Section | Status |
|---|---|---|
| Final model vs teacher | §1 (#055), §7, §9 (#050, with #055 notes) | ✅ corrected teacher |
| KD transfers detection generalization | §4 | ✅ holds with both teachers (#046, #047, #049, #050) |
| Teacher-quality vs data-scale analysis | §10 | ✅ corrected teacher |
| Ablations (component verdicts) | §2 | ⚠️ pre-fix teacher, 20K screening |
| α-sweep / α=0.7 optimum | §3 | ⚠️ pre-fix teacher |
| KD vs label-only pick accuracy (~50% P gain) | §3 | ⚠️ pre-fix teacher |
| Model-size U-curve | §5 | ⚠️ pre-fix teacher |
| Teacher-scale KD (size saturates at ~60K) | §7d | ⚠️ pre-fix teacher |

The ⚠️ results compare students against each other, all trained with the same (pre-fix)
teacher, so their relative conclusions are internally consistent. Whether each optimum (α,
architecture, size) is unchanged under the corrected teacher has not been re-tested.
