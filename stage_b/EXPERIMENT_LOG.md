# Experiment Log — EQT Knowledge Distillation

Project 26-2-R-3 · every training run is appended here automatically
(by `kd_framework/logbook.py`). Newest entries at the bottom.

Columns legend:
recall = detection recall on val split · MAE = mean |pick error| in ms ·
agreement = MSE between student and teacher output curves (lower = closer).

---

## [#001] smoke_test — 2026-07-14 18:43

**Dataset:** Iquique (320 train / 64 val) · **Hardware:** CPU (TF 2.11, before GPU setup)
**Student:** encoder [8, 16, 16, 32, 32] k[11, 9, 7, 7, 5] · res 3x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 1 epoch(s) · batch 32 · lr 0.001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.10265 · 76s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 90,803 (**4.11x smaller**) |
| File size (MB) | 4.85 | 0.55 |
| Latency (ms/trace) | 24.267 | 12.266 (**1.98x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 196.5 | 51928.4 |
| S-pick MAE (ms) | 158.8 | 46551.9 |

**Teacher-student agreement MSE:** det 0.130298 · P 0.00234 · S 0.0019
**Notes:** First end-to-end validation of the framework (CPU). Student picks not learned yet - only 1 epoch on 320 samples; KD agreement on P/S curves already low (0.0023/0.0019), showing the distillation signal works. Also found: teacher LSTM layers are incompatible with cuDNN GPU kernels.

## [#002] student_baseline — 2026-07-14 19:03

**Dataset:** Iquique (8,000 train / 1,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32, 32] k[11, 9, 7, 7, 5] · res 3x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 10 epoch(s) · batch 32 · lr 0.001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.00504 · 98s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 90,803 (**4.11x smaller**) |
| File size (MB) | 4.85 | 0.55 |
| Latency (ms/trace) | 12.009 | 1.659 (**7.24x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 2664.9 | 17754.4 |
| S-pick MAE (ms) | 4534.4 | 20020.1 |

**Teacher-student agreement MSE:** det 0.102851 · P 0.001698 · S 0.001234
**Notes:** First real GPU training run (RTX 3090, TF 2.10.1). Baseline student architecture from default config, trained on Iquique.

## [#003] stead_baseline — 2026-07-14 20:20

**Dataset:** STEAD (20,000 train / 2,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32, 32] k[11, 9, 7, 7, 5] · res 3x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 10 epoch(s) · batch 32 · lr 0.001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.00314 · 221s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 90,803 (**4.11x smaller**) |
| File size (MB) | 4.85 | 0.55 |
| Latency (ms/trace) | 12.55 | 1.634 (**7.68x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 32.0 | 37.7 |
| S-pick MAE (ms) | 153.6 | 517.8 |

**Teacher-student agreement MSE:** det 0.031863 · P 0.000374 · S 0.000277
**Notes:** Same baseline student as #002, now trained in-domain on STEAD (teacher's home dataset, mixed noise+earthquakes via seeded shuffle). First in-domain KD comparison.

## [#004] stead_full — 2026-07-15 18:37

**Dataset:** STEAD (100,000 train / 10,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32, 32] k[11, 9, 7, 7, 5] · res 3x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 20 epoch(s) · batch 32 · lr 0.001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.00261 · 1101s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 90,803 (**4.11x smaller**) |
| File size (MB) | 4.85 | 0.55 |
| Latency (ms/trace) | 12.696 | 1.643 (**7.73x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 30.4 | 46.4 |
| S-pick MAE (ms) | 189.7 | 98.6 |

**Teacher-student agreement MSE:** det 0.037986 · P 0.000408 · S 0.000255
**Notes:** Full-scale run: same baseline student, STEAD 100K train / 10K val, 20 epochs. Goal: close the S-pick gap seen in #003 (student 518ms vs teacher 154ms) with 5x more data and 2x more epochs.

## [#005] no_kd — 2026-07-15 19:13

**Dataset:** STEAD (20,000 train / 2,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32, 32] k[11, 9, 7, 7, 5] · res 3x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 10 epoch(s) · batch 32 · lr 0.001 · alpha=0.0 · loss_w [0.02, 0.4, 0.58] · final loss 0.00594 · 179s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 90,803 (**4.11x smaller**) |
| File size (MB) | 4.85 | 0.55 |
| Latency (ms/trace) | 9.295 | 1.506 (**6.17x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 32.9 | 60.2 |
| S-pick MAE (ms) | 168.7 | 564.7 |

**Teacher-student agreement MSE:** det 0.112503 · P 0.000376 · S 0.000532
**Notes:** Control experiment: IDENTICAL architecture and data to #003 (STEAD 20K/10 epochs) but alpha=0.0 — no knowledge distillation, hard labels only. The #003-vs-#005 delta isolates the pure contribution of KD. Promised in the project book (p.15).

## [#006] no_attention — 2026-07-15 19:48

**Dataset:** STEAD (20,000 train / 2,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32, 32] k[11, 9, 7, 7, 5] · res 3x32 · BiLSTM 16 · attn 0 head(s) · bottleneck 16
**Training:** 10 epoch(s) · batch 32 · lr 0.001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.00321 · 183s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 89,683 (**4.16x smaller**) |
| File size (MB) | 4.85 | 0.53 |
| Latency (ms/trace) | 9.502 | 1.333 (**7.13x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 32.7 | 37.2 |
| S-pick MAE (ms) | 152.4 | 522.8 |

**Teacher-student agreement MSE:** det 0.036238 · P 0.000436 · S 0.000272
**Notes:** Ablation: identical to #003 (STEAD 20K/10ep, alpha=0.7) but with the attention block removed (attention_heads=0). Isolates the contribution of self-attention to the student's performance.

## [#007] no_lstm — 2026-07-15 21:04

**Dataset:** STEAD (20,000 train / 2,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32, 32] k[11, 9, 7, 7, 5] · res 3x32 · BiLSTM 0 · attn 1 head(s) · bottleneck 16
**Training:** 10 epoch(s) · batch 32 · lr 0.001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.00359 · 186s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 84,531 (**4.42x smaller**) |
| File size (MB) | 4.85 | 0.52 |
| Latency (ms/trace) | 10.318 | 1.38 (**7.48x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 32.8 | 1319.9 |
| S-pick MAE (ms) | 155.8 | 1736.5 |

**Teacher-student agreement MSE:** det 0.052774 · P 0.000504 · S 0.000309
**Notes:** Ablation: BiLSTM removed. Tests whether attention alone provides enough temporal context; LSTM is the main sequential inference bottleneck.

## [#008] res_2 — 2026-07-15 21:38

**Dataset:** STEAD (20,000 train / 2,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32, 32] k[11, 9, 7, 7, 5] · res 2x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 10 epoch(s) · batch 32 · lr 0.001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.00326 · 210s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 84,339 (**4.43x smaller**) |
| File size (MB) | 4.85 | 0.51 |
| Latency (ms/trace) | 11.515 | 2.159 (**5.33x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 33.0 | 651.1 |
| S-pick MAE (ms) | 152.5 | 529.6 |

**Teacher-student agreement MSE:** det 0.032314 · P 0.000457 · S 0.000316
**Notes:** Ablation: residual blocks 3->2. Depth reduction probe.

## [#009] encoder_4 — 2026-07-15 22:17

**Dataset:** STEAD (20,000 train / 2,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32] k[11, 9, 7, 7] · res 3x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 10 epoch(s) · batch 32 · lr 0.001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.00292 · 218s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 67,123 (**5.56x smaller**) |
| File size (MB) | 4.85 | 0.44 |
| Latency (ms/trace) | 11.967 | 1.896 (**6.31x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 33.0 | 55.5 |
| S-pick MAE (ms) | 162.2 | 88.6 |

**Teacher-student agreement MSE:** det 0.032652 · P 0.000278 · S 0.000172
**Notes:** Ablation: encoder stages 5->4 (bottleneck at 375 samples instead of 188). Tests temporal-resolution sensitivity.

## [#010] tiny — 2026-07-15 22:53

**Dataset:** STEAD (20,000 train / 2,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [4, 8, 8, 16, 16] k[11, 9, 7, 7, 5] · res 3x16 · BiLSTM 8 · attn 1 head(s) · bottleneck 8
**Training:** 10 epoch(s) · batch 32 · lr 0.001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.00358 · 206s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 23,195 (**16.1x smaller**) |
| File size (MB) | 4.85 | 0.29 |
| Latency (ms/trace) | 12.861 | 2.338 (**5.5x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 32.7 | 665.9 |
| S-pick MAE (ms) | 155.5 | 2555.7 |

**Teacher-student agreement MSE:** det 0.04264 · P 0.000458 · S 0.000427
**Notes:** Ablation: half width everywhere (~25K params, ~15x compression). How low can we go?

## [#011] alpha_03 — 2026-07-15 23:32

**Dataset:** STEAD (20,000 train / 2,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32, 32] k[11, 9, 7, 7, 5] · res 3x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 10 epoch(s) · batch 32 · lr 0.001 · alpha=0.3 · loss_w [0.02, 0.4, 0.58] · final loss 0.00502 · 218s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 90,803 (**4.11x smaller**) |
| File size (MB) | 4.85 | 0.55 |
| Latency (ms/trace) | 11.684 | 1.826 (**6.4x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 33.0 | 657.7 |
| S-pick MAE (ms) | 153.5 | 521.0 |

**Teacher-student agreement MSE:** det 0.114131 · P 0.000449 · S 0.000407
**Notes:** Alpha sweep: alpha=0.3. With #003 (0.7) and #005 (0.0) completes the KD-weight curve. alpha=1.0 = pure KD, no hard labels.

## [#012] alpha_09 — 2026-07-16 00:10

**Dataset:** STEAD (20,000 train / 2,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32, 32] k[11, 9, 7, 7, 5] · res 3x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 10 epoch(s) · batch 32 · lr 0.001 · alpha=0.9 · loss_w [0.02, 0.4, 0.58] · final loss 0.00162 · 217s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 90,803 (**4.11x smaller**) |
| File size (MB) | 4.85 | 0.55 |
| Latency (ms/trace) | 11.306 | 1.619 (**6.98x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 32.5 | 671.6 |
| S-pick MAE (ms) | 153.7 | 1062.8 |

**Teacher-student agreement MSE:** det 0.011608 · P 0.000338 · S 0.000234
**Notes:** Alpha sweep: alpha=0.9. With #003 (0.7) and #005 (0.0) completes the KD-weight curve. alpha=1.0 = pure KD, no hard labels.

## [#013] alpha_10 — 2026-07-16 00:47

**Dataset:** STEAD (20,000 train / 2,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32, 32] k[11, 9, 7, 7, 5] · res 3x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 10 epoch(s) · batch 32 · lr 0.001 · alpha=1.0 · loss_w [0.02, 0.4, 0.58] · final loss 0.00064 · 196s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 90,803 (**4.11x smaller**) |
| File size (MB) | 4.85 | 0.55 |
| Latency (ms/trace) | 10.284 | 1.419 (**7.25x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 32.7 | 1301.9 |
| S-pick MAE (ms) | 152.8 | 1542.7 |

**Teacher-student agreement MSE:** det 0.009358 · P 0.000429 · S 0.00026
**Notes:** Alpha sweep: alpha=1.0. With #003 (0.7) and #005 (0.0) completes the KD-weight curve. alpha=1.0 = pure KD, no hard labels.

## [#014] combo_light — 2026-07-16 01:21

**Dataset:** STEAD (20,000 train / 2,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32] k[11, 9, 7, 7] · res 3x32 · BiLSTM 16 · attn 0 head(s) · bottleneck 16
**Training:** 10 epoch(s) · batch 32 · lr 0.001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.00294 · 193s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 66,003 (**5.66x smaller**) |
| File size (MB) | 4.85 | 0.42 |
| Latency (ms/trace) | 10.565 | 1.445 (**7.31x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 32.9 | 44.8 |
| S-pick MAE (ms) | 158.9 | 121.3 |

**Teacher-student agreement MSE:** det 0.030609 · P 0.000334 · S 0.000163
**Notes:** Combo v3 (revised mid-queue on #006-#009 evidence): encoder_4 (S-MAE 5.8x better, -26% params) + attention=removed; LSTM and 3 residual blocks kept (removals collapse picks).

## [#015] combo_full — 2026-07-16 05:23

**Dataset:** STEAD (100,000 train / 10,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32] k[11, 9, 7, 7] · res 3x32 · BiLSTM 16 · attn 0 head(s) · bottleneck 16
**Training:** 15 epoch(s) · batch 32 · lr 0.001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.00273 · 955s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 66,003 (**5.66x smaller**) |
| File size (MB) | 4.85 | 0.42 |
| Latency (ms/trace) | 10.093 | 1.6 (**6.31x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 31.1 | 49.7 |
| S-pick MAE (ms) | 131.7 | 132.9 |

**Teacher-student agreement MSE:** det 0.044132 · P 0.000341 · S 0.000231
**Notes:** Combo v3 (revised mid-queue on #006-#009 evidence): encoder_4 (S-MAE 5.8x better, -26% params) + attention=removed; LSTM and 3 residual blocks kept (removals collapse picks). Full scale: 100K/15ep — final-model candidate.

## [#016] combo_light_att — 2026-07-16 05:58

**Dataset:** STEAD (20,000 train / 2,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32] k[11, 9, 7, 7] · res 3x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 10 epoch(s) · batch 32 · lr 0.001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.00294 · 196s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 67,123 (**5.56x smaller**) |
| File size (MB) | 4.85 | 0.44 |
| Latency (ms/trace) | 10.494 | 1.428 (**7.35x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 33.3 | 35.9 |
| S-pick MAE (ms) | 167.1 | 114.7 |

**Teacher-student agreement MSE:** det 0.032387 · P 0.000295 · S 0.000181
**Notes:** Combo v3 (revised mid-queue on #006-#009 evidence): encoder_4 (S-MAE 5.8x better, -26% params) + attention=kept; LSTM and 3 residual blocks kept (removals collapse picks).

## [#017] res_1 — 2026-07-16 06:34

**Dataset:** STEAD (20,000 train / 2,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32, 32] k[11, 9, 7, 7, 5] · res 1x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 10 epoch(s) · batch 32 · lr 0.001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.00308 · 191s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 77,875 (**4.8x smaller**) |
| File size (MB) | 4.85 | 0.46 |
| Latency (ms/trace) | 10.028 | 1.397 (**7.18x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 32.7 | 35.3 |
| S-pick MAE (ms) | 103.5 | 529.6 |

**Teacher-student agreement MSE:** det 0.035492 · P 0.000322 · S 0.00026
**Notes:** Ablation: residual_blocks 3->1, completing the depth staircase (3: P=37.7ms / 2: P=651ms / 1: ?). Requested by user; verifies whether the res_2 collapse deepens gradually or is already a cliff.

## [#018] combo_att_res1 — 2026-07-16 11:11

**Dataset:** STEAD (20,000 train / 2,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32] k[11, 9, 7, 7] · res 1x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 10 epoch(s) · batch 32 · lr 0.001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.00296 · 196s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 54,195 (**6.89x smaller**) |
| File size (MB) | 4.85 | 0.35 |
| Latency (ms/trace) | 10.161 | 1.416 (**7.18x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 44.9 | 96.7 |
| S-pick MAE (ms) | 157.5 | 93.4 |

**Teacher-student agreement MSE:** det 0.034325 · P 0.000358 · S 0.000193
**Notes:** Synthesis of night findings: encoder_4 (#009 S-boost) + attention kept (#016) + single residual block (#017). ~54K params (~7x compression). Tests whether all three wins stack.

## [#019] res_2_rerun — 2026-07-16 11:47

**Dataset:** STEAD (20,000 train / 2,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32, 32] k[11, 9, 7, 7, 5] · res 2x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 10 epoch(s) · batch 32 · lr 0.001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.00313 · 197s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 84,339 (**4.43x smaller**) |
| File size (MB) | 4.85 | 0.51 |
| Latency (ms/trace) | 10.86 | 1.621 (**6.7x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 44.5 | 46.4 |
| S-pick MAE (ms) | 149.3 | 1069.8 |

**Teacher-student agreement MSE:** det 0.036747 · P 0.000361 · S 0.000275
**Notes:** Reliability rerun of #008 (res_2, P collapsed to 651ms) — verifying whether the collapse was training variance, given res_1 (#017) and res_3 (#003) both landed ~35-38ms.

## [#020] alpha_03_rerun — 2026-07-16 12:24

**Dataset:** STEAD (20,000 train / 2,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32, 32] k[11, 9, 7, 7, 5] · res 3x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 10 epoch(s) · batch 32 · lr 0.001 · alpha=0.3 · loss_w [0.02, 0.4, 0.58] · final loss 0.00501 · 220s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 90,803 (**4.11x smaller**) |
| File size (MB) | 4.85 | 0.55 |
| Latency (ms/trace) | 12.2 | 1.726 (**7.07x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 32.7 | 678.6 |
| S-pick MAE (ms) | 152.7 | 526.0 |

**Teacher-student agreement MSE:** det 0.112883 · P 0.000302 · S 0.000463
**Notes:** Reliability rerun of #011 (alpha=0.3, P collapsed) — variance check.

## [#021] flagship_full — 2026-07-16 18:17 — VOID (drive disconnect)

This run was invalidated: the E: data drive disconnected mid-training, so
the loader fed zeros and the model trivially converged (loss 1e-05, all
metrics null). It was re-run cleanly after E: was reconnected (see the
later flagship_full entry). Kept here only as a record of the incident.

## [#022] flagship_full — 2026-07-16 23:58

**Dataset:** STEAD (100,000 train / 10,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32] k[11, 9, 7, 7] · res 3x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 20 epoch(s) · batch 32 · lr 0.001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.00268 · 1109s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 67,123 (**5.56x smaller**) |
| File size (MB) | 4.85 | 0.44 |
| Latency (ms/trace) | 12.096 | 1.776 (**6.81x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 30.7 | 64.5 |
| S-pick MAE (ms) | 132.0 | 106.7 |

**Teacher-student agreement MSE:** det 0.034533 · P 0.000317 · S 0.000262
**Notes:** FINAL FLAGSHIP: winning architecture (encoder_4 + attention + LSTM + res_3 (67K), auto-selected from #018 results) at 100K/20 epochs. This is the final-model candidate for submission and K-NET evaluation.

## [#023] enc3 — 2026-07-17 00:42

**Dataset:** STEAD (20,000 train / 2,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 32] k[11, 9, 7] · res 3x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 10 epoch(s) · batch 32 · lr 0.001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.00299 · 231s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 61,427 (**6.08x smaller**) |
| File size (MB) | 4.85 | 0.4 |
| Latency (ms/trace) | 11.848 | 1.699 (**6.97x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 32.5 | 43.9 |
| S-pick MAE (ms) | 165.2 | 96.3 |

**Teacher-student agreement MSE:** det 0.029789 · P 0.000272 · S 0.000184
**Notes:** Refinement: encoder 3 stages (bottleneck ~750 samples). Does the S-benefit of shallower encoder continue past 4, or does P collapse? Extends the #009 depth curve.

## [#024] lstm8 — 2026-07-17 01:19

**Dataset:** STEAD (20,000 train / 2,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32] k[11, 9, 7, 7] · res 3x32 · BiLSTM 8 · attn 1 head(s) · bottleneck 16
**Training:** 10 epoch(s) · batch 32 · lr 0.001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.00297 · 199s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 63,219 (**5.91x smaller**) |
| File size (MB) | 4.85 | 0.42 |
| Latency (ms/trace) | 10.435 | 1.735 (**6.01x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 32.5 | 60.1 |
| S-pick MAE (ms) | 107.0 | 121.1 |

**Teacher-student agreement MSE:** det 0.032059 · P 0.000347 · S 0.00019
**Notes:** Refinement: BiLSTM 16->8. LSTM is critical (#007) and the slowest layer; find the minimum viable width for speed without accuracy loss.

## [#025] lstm32 — 2026-07-17 01:53

**Dataset:** STEAD (20,000 train / 2,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32] k[11, 9, 7, 7] · res 3x32 · BiLSTM 32 · attn 1 head(s) · bottleneck 16
**Training:** 10 epoch(s) · batch 32 · lr 0.001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.00287 · 192s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 78,003 (**4.79x smaller**) |
| File size (MB) | 4.85 | 0.48 |
| Latency (ms/trace) | 10.334 | 1.723 (**6.0x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 32.7 | 40.1 |
| S-pick MAE (ms) | 99.9 | 116.3 |

**Teacher-student agreement MSE:** det 0.031169 · P 0.000262 · S 0.00018
**Notes:** Refinement: BiLSTM 16->32. Does more recurrent memory improve pick precision?

## [#026] sigma20 — 2026-07-17 02:27

**Dataset:** STEAD (20,000 train / 2,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32] k[11, 9, 7, 7] · res 3x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 10 epoch(s) · batch 32 · lr 0.001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.0044 · 191s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 67,123 (**5.56x smaller**) |
| File size (MB) | 4.85 | 0.44 |
| Latency (ms/trace) | 10.499 | 1.519 (**6.91x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 44.8 | 57.2 |
| S-pick MAE (ms) | 158.4 | 96.7 |

**Teacher-student agreement MSE:** det 0.038886 · P 0.00071 · S 0.000558
**Notes:** Refinement: label gaussian sigma 10->20 (wider, easier target). Peak location unchanged so MAE metric stays fair. Tests whether softer hard-labels help S-pick learning.

## [#027] sigma5 — 2026-07-17 03:00

**Dataset:** STEAD (20,000 train / 2,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32] k[11, 9, 7, 7] · res 3x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 10 epoch(s) · batch 32 · lr 0.001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.00242 · 190s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 67,123 (**5.56x smaller**) |
| File size (MB) | 4.85 | 0.44 |
| Latency (ms/trace) | 10.097 | 1.723 (**5.86x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 32.8 | 66.9 |
| S-pick MAE (ms) | 111.2 | 141.4 |

**Teacher-student agreement MSE:** det 0.052012 · P 0.00034 · S 0.000231
**Notes:** Refinement: label sigma 10->5 (sharper target, more precise but harder to learn).

## [#028] win_res2 — 2026-07-17 03:34

**Dataset:** STEAD (20,000 train / 2,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32] k[11, 9, 7, 7] · res 2x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 10 epoch(s) · batch 32 · lr 0.001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.00291 · 193s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 60,659 (**6.16x smaller**) |
| File size (MB) | 4.85 | 0.39 |
| Latency (ms/trace) | 10.134 | 1.44 (**7.04x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 32.8 | 37.0 |
| S-pick MAE (ms) | 149.2 | 91.4 |

**Teacher-student agreement MSE:** det 0.035879 · P 0.000294 · S 0.000183
**Notes:** Refinement: winner arch with res_blocks 3->2. Residual curve is flat-ish; can we drop a block for free? (res_1 failed with encoder_4 in #018, res_2 untested in this combo.)

## [#029] attn2 — 2026-07-17 04:08

**Dataset:** STEAD (20,000 train / 2,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32] k[11, 9, 7, 7] · res 3x32 · BiLSTM 16 · attn 2 head(s) · bottleneck 16
**Training:** 10 epoch(s) · batch 32 · lr 0.001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.00291 · 188s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 68,195 (**5.48x smaller**) |
| File size (MB) | 4.85 | 0.44 |
| Latency (ms/trace) | 10.169 | 1.456 (**6.98x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 44.6 | 53.4 |
| S-pick MAE (ms) | 162.2 | 89.0 |

**Teacher-student agreement MSE:** det 0.028704 · P 0.000298 · S 0.000181
**Notes:** Refinement: 2 attention heads instead of 1. Attention helps in the shallow encoder (#016); does a second head help more? Cheap in params.

## [#030] resfilt24 — 2026-07-17 04:41

**Dataset:** STEAD (20,000 train / 2,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32] k[11, 9, 7, 7] · res 3x24 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 10 epoch(s) · batch 32 · lr 0.001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.00292 · 193s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 58,587 (**6.38x smaller**) |
| File size (MB) | 4.85 | 0.41 |
| Latency (ms/trace) | 9.868 | 1.441 (**6.85x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 32.8 | 48.7 |
| S-pick MAE (ms) | 107.2 | 115.5 |

**Teacher-student agreement MSE:** det 0.032876 · P 0.000303 · S 0.000168
**Notes:** Refinement: residual filters 32->24 (surgical, between working-32 and collapsing-16 from tiny). Extra compression probe.

## [#031] winner_seed7 — 2026-07-17 05:17

**Dataset:** STEAD (20,000 train / 2,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32] k[11, 9, 7, 7] · res 3x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 10 epoch(s) · batch 32 · lr 0.001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.00291 · 193s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 67,123 (**5.56x smaller**) |
| File size (MB) | 4.85 | 0.44 |
| Latency (ms/trace) | 10.051 | 1.55 (**6.48x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 33.9 | 59.4 |
| S-pick MAE (ms) | 142.2 | 93.2 |

**Teacher-student agreement MSE:** det 0.053246 · P 0.000477 · S 0.000198
**Notes:** Reliability: winner architecture, seed=7. With the default-seed runs this gives mean+/-std of the winner at screening scale, quantifying run-to-run variance for the thesis.

## [#032] winner_seed123 — 2026-07-17 05:52

**Dataset:** STEAD (20,000 train / 2,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32] k[11, 9, 7, 7] · res 3x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 10 epoch(s) · batch 32 · lr 0.001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.00294 · 196s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 67,123 (**5.56x smaller**) |
| File size (MB) | 4.85 | 0.44 |
| Latency (ms/trace) | 10.281 | 1.424 (**7.22x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 13.2 | 49.6 |
| S-pick MAE (ms) | 110.9 | 62.5 |

**Teacher-student agreement MSE:** det 0.039215 · P 0.000382 · S 0.000223
**Notes:** Reliability: winner architecture, seed=123. With the default-seed runs this gives mean+/-std of the winner at screening scale, quantifying run-to-run variance for the thesis.

## [#033] winner_seed2024 — 2026-07-17 06:26

**Dataset:** STEAD (20,000 train / 2,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32] k[11, 9, 7, 7] · res 3x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 10 epoch(s) · batch 32 · lr 0.001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.00292 · 192s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 67,123 (**5.56x smaller**) |
| File size (MB) | 4.85 | 0.44 |
| Latency (ms/trace) | 10.307 | 1.613 (**6.39x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 32.1 | 90.7 |
| S-pick MAE (ms) | 158.7 | 115.9 |

**Teacher-student agreement MSE:** det 0.046145 · P 0.000429 · S 0.000164
**Notes:** Reliability: winner architecture, seed=2024. With the default-seed runs this gives mean+/-std of the winner at screening scale, quantifying run-to-run variance for the thesis.

## [#034] winner_20ep — 2026-07-17 07:33

**Dataset:** STEAD (20,000 train / 2,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32] k[11, 9, 7, 7] · res 3x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 20 epoch(s) · batch 32 · lr 0.001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.0028 · 192s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 67,123 (**5.56x smaller**) |
| File size (MB) | 4.85 | 0.44 |
| Latency (ms/trace) | 10.449 | 1.547 (**6.75x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 32.8 | 48.9 |
| S-pick MAE (ms) | 156.5 | 132.5 |

**Teacher-student agreement MSE:** det 0.028434 · P 0.000294 · S 0.000179
**Notes:** Phase-2: winner at 20 epochs (vs 10) on 20K. Tests whether screening-scale results are epoch-limited.

## [#035] enc_wide — 2026-07-17 08:15

**Dataset:** STEAD (20,000 train / 2,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [16, 32, 32, 64] k[11, 9, 7, 7] · res 3x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 10 epoch(s) · batch 32 · lr 0.001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.00288 · 243s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 165,779 (**2.25x smaller**) |
| File size (MB) | 4.85 | 0.82 |
| Latency (ms/trace) | 11.42 | 1.494 (**7.64x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 32.4 | 56.3 |
| S-pick MAE (ms) | 155.8 | 113.7 |

**Teacher-student agreement MSE:** det 0.035201 · P 0.000337 · S 0.000163
**Notes:** Phase-2: wider encoder filters [16,32,32,64] (more capacity for P-pick precision, still shallow-4 for S benefit). ~2x encoder params.

## [#036] sigma20_lstm32 — 2026-07-17 08:49

**Dataset:** STEAD (20,000 train / 2,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32] k[11, 9, 7, 7] · res 3x32 · BiLSTM 32 · attn 1 head(s) · bottleneck 16
**Training:** 10 epoch(s) · batch 32 · lr 0.001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.0043 · 192s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 78,003 (**4.79x smaller**) |
| File size (MB) | 4.85 | 0.48 |
| Latency (ms/trace) | 10.267 | 1.542 (**6.66x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 32.8 | 61.1 |
| S-pick MAE (ms) | 107.5 | 91.0 |

**Teacher-student agreement MSE:** det 0.032067 · P 0.000809 · S 0.000506
**Notes:** Phase-2 combo: sigma=20 + BiLSTM=32 (pending phase-1 confirmation both help individually).

## [#037] attn2_sigma20 — 2026-07-17 09:23

**Dataset:** STEAD (20,000 train / 2,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32] k[11, 9, 7, 7] · res 3x32 · BiLSTM 16 · attn 2 head(s) · bottleneck 16
**Training:** 10 epoch(s) · batch 32 · lr 0.001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.00433 · 193s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 68,195 (**5.48x smaller**) |
| File size (MB) | 4.85 | 0.44 |
| Latency (ms/trace) | 9.899 | 1.495 (**6.62x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 33.3 | 43.0 |
| S-pick MAE (ms) | 156.3 | 121.3 |

**Teacher-student agreement MSE:** det 0.034305 · P 0.000609 · S 0.000443
**Notes:** Phase-2 combo: 2 attention heads + sigma=20.

## [#038] enc3_res2 — 2026-07-17 10:01

**Dataset:** STEAD (20,000 train / 2,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 32] k[11, 9, 7] · res 2x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 10 epoch(s) · batch 32 · lr 0.001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.00296 · 200s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 54,963 (**6.8x smaller**) |
| File size (MB) | 4.85 | 0.35 |
| Latency (ms/trace) | 10.732 | 1.555 (**6.9x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 33.3 | 39.4 |
| S-pick MAE (ms) | 111.1 | 122.5 |

**Teacher-student agreement MSE:** det 0.034234 · P 0.000282 · S 0.000175
**Notes:** Best-of-both combo: encoder_3 (S-boost) + res_2 (free win in #win_res2). Most-compressed strong candidate.

## [#039] flagship_v2_res2 — 2026-07-17 16:12

**Dataset:** STEAD (100,000 train / 10,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32] k[11, 9, 7, 7] · res 2x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 20 epoch(s) · batch 32 · lr 0.001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.00259 · 1294s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 60,659 (**6.16x smaller**) |
| File size (MB) | 4.85 | 0.39 |
| Latency (ms/trace) | 11.416 | 1.718 (**6.64x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 17.4 | 45.3 |
| S-pick MAE (ms) | 170.1 | 104.7 |

**Teacher-student agreement MSE:** det 0.040625 · P 0.000207 · S 0.000221
**Notes:** FINAL FLAGSHIP v2: win_res2 architecture (encoder_4 + attention + LSTM + res_2, 60.7K params, 6.16x compression) at 100K/20ep. Top screening candidate — validates whether dropping a residual block beats the res_3 flagship at full scale.

## [#040] flagship_v3_enc3res2 — 2026-07-17 22:32

**Dataset:** STEAD (100,000 train / 10,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 32] k[11, 9, 7] · res 2x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 20 epoch(s) · batch 32 · lr 0.001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.00271 · 1067s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 54,963 (**6.8x smaller**) |
| File size (MB) | 4.85 | 0.35 |
| Latency (ms/trace) | 10.339 | 1.412 (**7.32x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 17.6 | 72.2 |
| S-pick MAE (ms) | 135.0 | 112.6 |

**Teacher-student agreement MSE:** det 0.04053 · P 0.00035 · S 0.00022
**Notes:** FINAL FLAGSHIP v3: enc3_res2 architecture (encoder_3 + attention + LSTM + res_2, ~55K params, 6.8x compression) at 100K/20ep. Most-compressed strong candidate for the multi-domain generalization comparison.

## [#041] flagship_v2_seed7 — 2026-07-18 04:03

**Dataset:** STEAD (100,000 train / 10,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32] k[11, 9, 7, 7] · res 2x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 20 epoch(s) · batch 32 · lr 0.001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.00259 · 924s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 60,659 (**6.16x smaller**) |
| File size (MB) | 4.85 | 0.39 |
| Latency (ms/trace) | 11.021 | 1.548 (**7.12x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 31.7 | 9.6 |
| S-pick MAE (ms) | 125.6 | 96.2 |

**Teacher-student agreement MSE:** det 0.04375 · P 0.00016 · S 0.000184
**Notes:** Reliability repeat of the WINNING model (flagship_v2, 61K) at full scale with seed=7. Together with the seed-42 run this gives a two-seed mean for the final reported numbers.

## [#042] flagship_v2_nokd — 2026-07-18 09:20

**Dataset:** STEAD (100,000 train / 10,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32] k[11, 9, 7, 7] · res 2x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 20 epoch(s) · batch 32 · lr 0.001 · alpha=0.0 · loss_w [0.02, 0.4, 0.58] · final loss 0.00484 · 930s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 60,659 (**6.16x smaller**) |
| File size (MB) | 4.85 | 0.39 |
| Latency (ms/trace) | 9.958 | 1.625 (**6.13x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 30.9 | 52.1 |
| S-pick MAE (ms) | 136.1 | 107.6 |

**Teacher-student agreement MSE:** det 0.120904 · P 0.000385 · S 0.000398
**Notes:** Full-scale KD control: IDENTICAL to flagship_v2 (61K winner, STEAD 100K/20ep, seed 42) but alpha=0.0 — no distillation, hard labels only. The v2-vs-this delta is the definitive full-scale measurement of KD's contribution on the final model. Closes the screening-scale-only gap of #003-vs-#005.

## [#043] flagship_v2_seed123 — 2026-07-18 15:19

**Dataset:** STEAD (100,000 train / 10,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32] k[11, 9, 7, 7] · res 2x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 20 epoch(s) · batch 32 · lr 0.001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.0027 · 1058s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 60,659 (**6.16x smaller**) |
| File size (MB) | 4.85 | 0.39 |
| Latency (ms/trace) | 11.417 | 1.893 (**6.03x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 28.9 | 23.3 |
| S-pick MAE (ms) | 135.3 | 101.8 |

**Teacher-student agreement MSE:** det 0.031444 · P 0.00025 · S 0.000172
**Notes:** Third full-scale seed of the winning model (flagship_v2, 61K). With seeds 42 and 7 this completes n=3 statistics for the final reported numbers.

## [#044] flagship_final_500k — 2026-07-19 10:13

**Dataset:** STEAD (500,000 train / 10,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32] k[11, 9, 7, 7] · res 2x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 12 epoch(s) · batch 32 · lr 0.001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.00255 · 5299s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 60,659 (**6.16x smaller**) |
| File size (MB) | 4.85 | 0.39 |
| Latency (ms/trace) | 12.022 | 1.526 (**7.88x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 26.1 | 40.2 |
| S-pick MAE (ms) | 154.9 | 104.9 |

**Teacher-student agreement MSE:** det 0.031913 · P 0.000171 · S 0.000172
**Notes:** FINAL-FINAL model: winning architecture (61K, enc4+res2+LSTM16+attn1, alpha=0.7) trained on 500K STEAD samples (~40% of dataset), 12 epochs. Completes the data-scaling curve 20K->100K->500K and produces the submission-grade model artifact.

## [#045] teacher_scale_kd — 2026-07-19 16:40

**Dataset:** STEAD (100,000 train / 10,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32, 32, 64, 64] k[11, 9, 7, 7, 5, 5, 3] · res 5x64 · BiLSTM 32 · attn 1 head(s) · bottleneck 16
**Training:** 20 epoch(s) · batch 32 · lr 0.001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.00256 · 1147s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 333,299 (**1.12x smaller**) |
| File size (MB) | 4.85 | 1.55 |
| Latency (ms/trace) | 11.979 | 1.96 (**6.11x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 31.1 | 45.4 |
| S-pick MAE (ms) | 133.6 | 116.6 |

**Teacher-student agreement MSE:** det 0.035128 · P 0.000232 · S 0.000261
**Notes:** OPEN QUESTION: architecture vs learning. A teacher-SCALE model (7-stage encoder, 5x64 residual, BiLSTM32 — closest our builder gets to the original 373K architecture) trained with the SAME KD recipe as the student (alpha=0.7, STEAD 100K/20ep). If it beats the 61K student -> size still helps given better learning; if not -> the task saturates and compression is free. Compare against: teacher (original training) and student 61K.

## [#046] flagship_v2_res2_fixedteacher — 2026-10-08 02:35

**Dataset:** STEAD (100,000 train / 10,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32] k[11, 9, 7, 7] · res 2x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 20 epoch(s) · batch 32 · lr 0.001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.00269 · 906s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 60,659 (**6.16x smaller**) |
| File size (MB) | 4.85 | 0.39 |
| Latency (ms/trace) | 10.492 | 1.651 (**6.35x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 30.5 | 61.2 |
| S-pick MAE (ms) | 81.1 | 76.7 |

**Teacher-student agreement MSE:** det 0.043899 · P 0.000378 · S 0.000152
**Notes:** Retrain with CORRECTED teacher (E,N,Z channel order + deterministic, fixed 2026-10-07). Identical to flagship_v2_res2 (61K, enc4+res2+LSTM16+attn1, alpha=0.7, 100K/20ep, seed 42) — the only change is the teacher's soft labels. Tests whether the degraded teacher held back the student (esp. S-pick MAE).

## [#047] flagship_v2_res2_fixedteacher_rep2 — 2026-10-08 07:46

**Dataset:** STEAD (100,000 train / 10,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32] k[11, 9, 7, 7] · res 2x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 20 epoch(s) · batch 32 · lr 0.001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.00269 · 898s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 60,659 (**6.16x smaller**) |
| File size (MB) | 4.85 | 0.39 |
| Latency (ms/trace) | 11.118 | 1.557 (**7.14x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 30.5 | 71.1 |
| S-pick MAE (ms) | 81.1 | 85.9 |

**Teacher-student agreement MSE:** det 0.044065 · P 0.000348 · S 0.000157
**Notes:** Replicate of #046 (corrected teacher, 100K/20ep). Same data seed 42 (keeps the held-out pool clean); weight init is unseeded, so this is an independent init. #046 improved S (held-out 122->105 ms) but worsened P (32->52 ms); this run tests whether the P drop is init variance or a real effect of the corrected teacher.

## [#048] flagship_v2_res2_branchalpha — 2026-10-08 14:00

**Dataset:** STEAD (100,000 train / 10,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32] k[11, 9, 7, 7] · res 2x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 20 epoch(s) · batch 32 · lr 0.001 · alpha=[0.7, 0.3, 0.7] · loss_w [0.02, 0.4, 0.58] · final loss 0.00331 · 1095s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 60,659 (**6.16x smaller**) |
| File size (MB) | 4.85 | 0.39 |
| Latency (ms/trace) | 11.733 | 1.739 (**6.75x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 30.5 | 54.7 |
| S-pick MAE (ms) | 81.1 | 102.4 |

**Teacher-student agreement MSE:** det 0.040133 · P 0.000397 · S 0.000179
**Notes:** Per-branch alpha with the corrected teacher: alpha [det, P, S] = [0.7, 0.3, 0.7]. #046/#047 (corrected teacher, alpha 0.7 everywhere) improved S but lost ~8 points of P picks within 100 ms. Hypothesis: the confident corrected-teacher P curves dominate the P branch at 70% KD weight. Here P leans on ground truth (70% labels) while detection and S keep the teacher blend. Otherwise identical to #046 (61K, 100K/20ep, data seed 42).

## [#049] flagship_final_500k_fixedteacher — 2026-10-13 07:51

**Dataset:** STEAD (500,000 train / 10,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32] k[11, 9, 7, 7] · res 2x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 12 epoch(s) · batch 32 · lr 0.001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.00256 · 5353s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 60,659 (**6.16x smaller**) |
| File size (MB) | 4.85 | 0.39 |
| Latency (ms/trace) | 11.753 | 2.067 (**5.69x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 14.9 | 12.4 |
| S-pick MAE (ms) | 96.7 | 96.4 |

**Teacher-student agreement MSE:** det 0.0343 · P 0.000172 · S 8.5e-05
**Notes:** Option B: the final-model recipe (#044 flagship_final_500k: 61K, enc4+res2+LSTM16+attn1, alpha=0.7, STEAD 500K/12ep, data seed 42) retrained with the CORRECTED teacher (E,N,Z + deterministic). At 100K the corrected teacher improved S (esp. cross-domain) but cost ~7 points of P within 100 ms (#046-#048). Tests whether 5x more data closes the P gap. #044 stays the submitted model; this run is for the analysis chapter.

## [#050] flagship_final_500k_finetune — 2026-10-25 17:45

**Dataset:** STEAD (500,000 train / 10,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32] k[11, 9, 7, 7] · res 2x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 3 epoch(s) · batch 32 · lr 0.0001 · alpha=0.7 · loss_w [0.02, 0.4, 0.58] · final loss 0.00251 · 4539s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 60,659 (**6.16x smaller**) |
| File size (MB) | 4.85 | 0.39 |
| Latency (ms/trace) | 8.731 | 1.471 (**5.94x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 14.9 | 10.2 |
| S-pick MAE (ms) | 96.7 | 96.0 |

**Teacher-student agreement MSE:** det 0.032042 · P 0.000155 · S 7.2e-05
**Notes:** Fine-tune of the submitted model #049 (flagship_final_500k_fixedteacher): starts from its weights and trains 3 more epochs at 10x lower learning rate (1e-4), same data (500K, seed 42), corrected teacher, alpha 0.7. #049 loss was still falling at epoch 12 (plateau then drop at epochs 9-10) with a fixed lr of 1e-3. Target: its one weakness, 11/800 S picks off by >1 s. Adopted only if it keeps P parity and reduces S outliers.

## [#051] pilot_shiftaug_100k — 2026-12-06 20:15

**Dataset:** STEAD (100,000 train / 10,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32] k[11, 9, 7, 7] · res 2x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 5 epoch(s) · batch 32 · lr 0.0003 · alpha=[0.7, 0.3, 0.7] · loss_w [0.02, 0.4, 0.58] · final loss 0.00291 · 938s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 60,659 (**6.16x smaller**) |
| File size (MB) | 4.85 | 0.39 |
| Latency (ms/trace) | 9.474 | 1.542 (**6.14x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 30.5 | 32.0 |
| S-pick MAE (ms) | 81.1 | 81.1 |

**Teacher-student agreement MSE:** det 0.067148 · P 0.000259 · S 0.000152
**Notes:** Pilot of the new recipe, fine-tuned from #050 on 100K for 5 epochs: (1) shift augmentation (roll, p=0.8) so P cannot be picked from STEAD's round-position prior, (2) P branch leans on labels (alpha [0.7, 0.3, 0.7]) because the teacher itself snaps P to round positions, (3) noise traces learn from labels only, (4) cosine LR 3e-4 -> 1e-5. Judged on rolled held-out STEAD and window-corrected cross-domain data.

## [#052] pilot_shiftaug_b_100k — 2026-12-06 21:38

**Dataset:** STEAD (100,000 train / 10,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32] k[11, 9, 7, 7] · res 2x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 5 epoch(s) · batch 32 · lr 0.0003 · alpha=[0.7, 0.3, 0.7] · loss_w [0.02, 0.4, 0.58] · final loss 0.00334 · 942s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 60,659 (**6.16x smaller**) |
| File size (MB) | 4.85 | 0.39 |
| Latency (ms/trace) | 9.242 | 1.546 (**5.98x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 30.5 | 25.9 |
| S-pick MAE (ms) | 81.1 | 79.5 |

**Teacher-student agreement MSE:** det 0.04021 · P 0.000261 · S 0.000154
**Notes:** Pilot of the new recipe, fine-tuned from #050 on 100K for 5 epochs: (1) shift augmentation (roll, p=0.8) so P cannot be picked from STEAD's round-position prior, (2) P branch leans on labels (alpha [0.7, 0.3, 0.7]) because the teacher itself snaps P to round positions, (3) on noise traces only the P and S branches learn from labels alone; detection keeps the teacher (pilot A gated all three and lost cross-domain detection: GEOFON 95% -> 14%), (4) cosine LR 3e-4 -> 1e-5. Judged on rolled held-out STEAD and window-corrected cross-domain data.

## [#053] flagship_shiftaug_500k — 2026-12-07 03:48

**Dataset:** STEAD (500,000 train / 10,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32] k[11, 9, 7, 7] · res 2x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 4 epoch(s) · batch 32 · lr 0.0003 · alpha=[0.7, 0.3, 0.7] · loss_w [0.02, 0.4, 0.58] · final loss 0.00328 · 4921s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 60,659 (**6.16x smaller**) |
| File size (MB) | 4.85 | 0.39 |
| Latency (ms/trace) | 9.773 | 1.583 (**6.17x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 14.9 | 22.6 |
| S-pick MAE (ms) | 96.7 | 97.2 |

**Teacher-student agreement MSE:** det 0.033621 · P 0.000208 · S 7.3e-05
**Notes:** New recipe at full scale, fine-tuned from #050 on 500K for 4 epochs (pilots #051, #052): (1) shift augmentation (roll, p=0.8) so P cannot be picked from STEAD's round-position prior, (2) P branch leans on labels (alpha [0.7, 0.3, 0.7]) because the teacher itself snaps P to round positions, (3) on noise traces only the P and S branches learn from labels alone; detection keeps the teacher (pilot A gated all three and lost cross-domain detection: GEOFON 95% -> 14%), (4) cosine LR 3e-4 -> 1e-5. Judged on rolled held-out STEAD and window-corrected cross-domain data.

## [#054] pilot_shiftaug_c_100k — 2026-12-07 05:13

**Dataset:** STEAD (100,000 train / 10,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32] k[11, 9, 7, 7] · res 2x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 5 epoch(s) · batch 32 · lr 0.0003 · alpha=[0.7, 0.3, 0.7] · loss_w [0.02, 0.4, 0.58] · final loss 0.00339 · 928s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 60,659 (**6.16x smaller**) |
| File size (MB) | 4.85 | 0.39 |
| Latency (ms/trace) | 9.635 | 1.636 (**5.89x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 30.5 | 23.6 |
| S-pick MAE (ms) | 81.1 | 75.9 |

**Teacher-student agreement MSE:** det 0.040149 · P 0.000251 · S 0.000152
**Notes:** Pilot C (no noise gating at all; tests whether the P,S gating of pilot B is what costs GEOFON detection). Pilot of the new recipe, fine-tuned from #050 on 100K for 5 epochs: (1) shift augmentation (roll, p=0.8) so P cannot be picked from STEAD's round-position prior, (2) P branch leans on labels (alpha [0.7, 0.3, 0.7]) because the teacher itself snaps P to round positions, (3) on noise traces only the P and S branches learn from labels alone; detection keeps the teacher (pilot A gated all three and lost cross-domain detection: GEOFON 95% -> 14%), (4) cosine LR 3e-4 -> 1e-5. Judged on rolled held-out STEAD and window-corrected cross-domain data.

## [#055] flagship_shiftaug_scratch_500k — 2026-12-10 11:05

**Dataset:** STEAD (500,000 train / 10,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32] k[11, 9, 7, 7] · res 2x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 12 epoch(s) · batch 32 · lr 0.001 · alpha=[0.7, 0.3, 0.7] · loss_w [0.02, 0.4, 0.58] · final loss 0.00334 · 6606s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 60,659 (**6.16x smaller**) |
| File size (MB) | 4.85 | 0.39 |
| Latency (ms/trace) | 10.162 | 1.5 (**6.77x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 14.9 | 41.8 |
| S-pick MAE (ms) | 96.7 | 101.4 |

**Teacher-student agreement MSE:** det 0.033322 · P 0.00035 · S 7.7e-05
**Notes:** From-scratch run of the #053 recipe (no init_from): 61K student, corrected teacher, STEAD 500K x 12 epochs, shift augmentation (roll p=0.8), alpha [det 0.7, P 0.3, S 0.7], on noise traces P and S learn from labels only, cosine LR 1e-3 -> 1e-5. Checks that #053's results do not depend on starting from #050.

## [#056] flagship_shiftaug_scratch_500k_rep2 — 2026-12-17 15:53

**Dataset:** STEAD (500,000 train / 10,000 val) · **Hardware:** NVIDIA GeForce RTX 3090
**Student:** encoder [8, 16, 16, 32] k[11, 9, 7, 7] · res 2x32 · BiLSTM 16 · attn 1 head(s) · bottleneck 16
**Training:** 12 epoch(s) · batch 32 · lr 0.001 · alpha=[0.7, 0.3, 0.7] · loss_w [0.02, 0.4, 0.58] · final loss 0.00334 · 5229s/epoch

| Metric | Teacher | Student |
|---|---|---|
| Parameters | 373,495 | 60,659 (**6.16x smaller**) |
| File size (MB) | 4.85 | 0.39 |
| Latency (ms/trace) | 10.23 | 1.28 (**7.99x faster**) |
| Detection recall | 1.0 | 1.0 |
| P-pick MAE (ms) | 14.9 | 42.2 |
| S-pick MAE (ms) | 96.7 | 96.2 |

**Teacher-student agreement MSE:** det 0.034495 · P 0.000358 · S 7.3e-05
**Notes:** Repeat of #055 (identical config and data split, data.seed 42 so the held-out test pool stays disjoint). Differs only in weight initialization and batch order, which the code does not seed. Measures run-to-run variance of the submitted recipe.
