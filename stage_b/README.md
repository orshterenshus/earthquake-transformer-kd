# EQT-KD — Knowledge Distillation Framework for EQTransformer

**Project 26-2-R-3 · Compressing the Earthquake Transformer via Knowledge Distillation**
Or Shterenshus & Shiraz Balmas

A configurable framework that compresses the pretrained **EQTransformer**
seismic detection model into smaller "student" models via **Knowledge
Distillation (KD)**, and evaluates the accuracy/efficiency trade-off.

The deliverable is both:
1. **The framework** — reusable, config-driven code (this repo), and
2. **The compressed student model** it produces, with the results that prove it works.

---

## How it works

```
                     config/default.yaml
                             │
        ┌────────────────────┼────────────────────┐
        ▼                    ▼                    ▼
  teacher.py           student.py              data.py
  loads frozen         builds compact          SeisBench dataset
  EQTransformer        model from config       (STEAD / Iquique / ...)
        │                    │                    │
        └────────────► distiller.py ◄────────────┘
                       KD training:
                       total = α·KD(teacher curves)
                             + (1-α)·BCE(ground truth)
                             │
                             ▼
                       evaluate.py
              accuracy (recall, P/S MAE, agreement)
              efficiency (params, size, latency)
```

Every architectural choice of the student (encoder stages, filters,
residual blocks, BiLSTM, attention) is set in the YAML config — the
ablation study is performed by editing config values, not code.

## Project layout

```
stage_b/
├── config/default.yaml      ← all experiment settings
├── kd_framework/
│   ├── student.py           ← config-driven student builder
│   ├── teacher.py           ← frozen teacher loader
│   ├── data.py              ← SeisBench data + label generation
│   ├── distiller.py         ← KD training loop (α-weighted combined loss)
│   └── evaluate.py          ← accuracy + efficiency comparison
├── scripts/train.py         ← end-to-end run
├── models/teacher/          ← EqT_original_model.h5 (373,495 params)
├── experiments/             ← outputs: student_model.h5, history, evaluation
└── datasets/                ← (SeisBench caches to ~/.seisbench by default)
```

## Setup

```bash
# 1. create the environment (Python 3.9)
conda create -n eqt python=3.9 -y
conda activate eqt
# 2. GPU support (optional, RTX-class): last native-Windows-GPU TF is 2.10
conda install -c conda-forge cudatoolkit=11.2 cudnn=8.1 -y
# 3. Python dependencies
pip install -r requirements.txt
# 4. clone the EQTransformer repo (provides the teacher's custom Keras layers)
#    and place EqT_original_model.h5 in models/teacher/
```

See `requirements.txt` for exact versions and the SeisBench/Windows download note.

## Quick start

```bash
conda activate eqt
cd stage_b
# reproduce the recommended model (#055) in one run (~20 h on an RTX 3090):
# (copy the config and change experiment_name first, otherwise the submitted model is overwritten)
python scripts/train.py --config config/my_run.yaml
```

Outputs land in `experiments/<experiment_name>/`:
`student_model.h5`, `history.json`, `evaluation.json`. Every run is also appended
automatically to `EXPERIMENT_LOG.md`.

## Recommended model & results

The recommended model is the **61K-parameter** student
`experiments/flagship_shiftaug_scratch_500k/student_model.h5` (experiment #055), trained from
scratch with the shift-augmented recipe. Measured against the original EQTransformer (the teacher)
on data the student never saw. The teacher's authors trained it on STEAD, so it had probably seen most
of the STEAD test events; on traces held out for both models the result is the same (FINDINGS §1,
`scripts/eval_teacher_unseen.py`):

| | Teacher | Student #055 |
|---|---|---|
| Parameters / file | 373,495 · 1.81 MB (4.85 MB as published, with optimizer state) | 60,659 · 0.39 MB (6.16× fewer) |
| Time per 60 s trace, CPU / GPU | 13.0 / 10.2 ms | 7.6 / 1.5 ms |
| P picks within 0.1 s, STEAD with the arrival at an arbitrary position | 65% | **91%** |
| P picks within 0.1 s, Chile / Switzerland / Italy | 21 / 36 / 31% | **61 / 85 / 69%** |
| S picks within 0.1 s, Chile / Switzerland / Italy | 30 / 75 / 54% | 30 / 72 / 52% |
| Detection, Chile / Switzerland / Italy / Japan | 100 / 100 / 99.9 / 100% | 100 / 99.9 / 99.5 / 100% |
| Detection, teleseismic (GEOFON) | 100% | 74% |
| False events on noise, EQTransformer's own event rule | 50.5% | **0.25%** |

The same student trained without distillation misses 4.5% of events in Switzerland, 12% in
Italy and 87% of teleseismic events: distillation is what transfers the teacher's detection
robustness to unseen regions. Weak spots: teleseismic detection, and a tail of large S errors
(S mean error 128 ms vs the teacher's 84 ms on STEAD, while the share of S picks within 0.1 s
matches the teacher). Alternatives: #053 (`flagship_shiftaug_500k`, a fine-tune of #050) has
fewer large S errors and slightly lower P abroad; #050 detects 95.5% of teleseismic events but
relies on STEAD's fixed P position.

Full analysis of all 55 experiments, including two audits of the evaluation pipeline, is in
**`FINDINGS.md`** (start with §0; #055 is §0g).

### Two pitfalls this project found

- **The teacher needs two corrections** (`kd_framework/teacher.py`): its input channels are
  reordered to E,N,Z (SeisBench serves Z,N,E), and its built-in Monte-Carlo dropout is
  disabled. FINDINGS §6b.
- **STEAD places most P arrivals on whole-second marks 4–9 s into the trace.** Models trained
  and tested on STEAD as stored, the original EQTransformer included, learn to expect P there;
  test with `scripts/shift_robustness.py`, train with `data.augment_shift`. FINDINGS §0a.

### Training options beyond the basic KD loss

| Config key | Effect |
|---|---|
| `training.alpha` | one number, or per branch `[det, P, S]` |
| `training.noise_labels_only` | on noise traces, learn from labels only (bool, or per branch) |
| `training.lr_end` | cosine learning-rate decay from `learning_rate` to this value |
| `training.init_from` | start from a saved student (fine-tuning) |
| `data.augment_shift` | probability of rolling a training trace so the arrivals land at a random position |
| `data.legacy_squeeze` | reproduce the pre-December loader (squeezes non-STEAD traces); for old results only |

## Evaluation scripts

| Script | What it produces |
|---|---|
| `scripts/eval_crossdomain.py` | detection and P/S pick accuracy on STEAD, Iquique, ETHZ, GEOFON and INSTANCE, several models in one pass (`--students run_a run_b`) |
| `scripts/shift_robustness.py` | P/S accuracy on held-out STEAD as stored and with arrivals moved to arbitrary positions (`--students …`) |
| `scripts/eval_accuracy.py` | precision / recall / F1 / pick-success-% / CPU latency |
| `scripts/eqt_style_detection.py` | false alarms and recall under EQTransformer's own event rule |
| `scripts/eval_teacher_unseen.py` | both models on STEAD traces that neither was trained on |
| `scripts/threshold_sweep.py` | precision-recall curve vs detection threshold |
| `scripts/eval_knet.py` | K-NET cross-domain (detection + teacher-student agreement) |
| `scripts/quantize.py` | TFLite fp16/int8 size + accuracy |
| `scripts/eval_multidomain.py` | older cross-domain table; its labeled-domain pick numbers predate the loader fix |

Scripts that take one model use `--student experiments/<run>/student_model.h5`.

## Datasets

| Dataset | Size | Role |
|---|---|---|
| **STEAD** (SeisBench) | ~86 GB | training (USA) — same data EQTransformer was trained on; held-out pool for testing |
| **Iquique** (SeisBench) | ~5 GB | cross-domain test (Chile) |
| **ETHZ** (SeisBench) | ~22 GB | cross-domain test (Switzerland) |
| **GEOFON** (SeisBench) | ~26 GB | cross-domain test (global, teleseismic) |
| **InstanceCounts** (SeisBench) | ~168 GB | cross-domain test (Italy) |
| **K-NET** (NIED, Japan) | manual download | cross-domain test, unlabeled (requires NIED account) |

Non-STEAD traces are resampled to 100 Hz by their sampling rate and cut to a 60 s window
with P 5–9 s in (`kd_framework/data.py`).

Change `data.dataset` in the config to switch.

**Dataset storage:** the SeisBench cache lives on the dedicated SSD at
`E:\seisbench` (set via the `SEISBENCH_CACHE_ROOT` environment variable).
ETHZ and GEOFON are on D: and InstanceCounts on F:, linked into the cache with
directory junctions, so all three drives must be connected.

**Windows note:** SeisBench's automatic downloader has a Windows bug
(it builds remote URLs with `os.path.join`, producing a backslash that the
server rejects). Datasets are therefore fetched with the helper environment
`sbdl` (Python 3.11) using `seisbench.util.download_http` directly into the
cache — after which every environment loads them from cache with no
download step involved.

## Running an ablation study

Copy `config/default.yaml`, change one architecture value
(e.g. `residual_blocks: 3 -> 2`), give it a new `experiment_name`, and run
`train.py` with the new config. Each run writes its own evaluation report,
so variants can be compared side by side.
