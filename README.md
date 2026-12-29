# Compressing the Earthquake Transformer via Knowledge Distillation

**Capstone Project – Phase A (61998) and Phase B (61999) | Braude College of Engineering**
Software Engineering Department

Project code: 26-2-R-3

## Authors
- Or Shterenshus
- Shiraz Balmas Shterenshus

**Advisors:** Mrs. Elena Kramer, Dr. Dan Lemberg

## Overview
This project investigates compressing the **Earthquake Transformer (EQTransformer)**
using **Knowledge Distillation**, in order to reduce model size, memory usage,
and inference time while preserving earthquake detection and P/S-wave phase-picking
performance. The goal is to enable efficient real-time seismic analysis on
resource-constrained edge devices.

Inspired by DistilBERT, a compressed **student** model is trained to reproduce the
probability curves of the original EQTransformer **teacher** model.

## Datasets
- **STEAD** – Stanford Earthquake Dataset (training & evaluation)
- **K-NET** – Japanese strong-motion dataset (cross-domain evaluation)

## Repository Structure
| Path | Description |
|------|-------------|
| `stage_b/` | Phase B: the distillation framework, trained models, results and findings |
| `docs/` | Project books (Phase A and Phase B) and Phase A presentation |
| `EQTransformer test run/` | Phase A baseline run of the original EQTransformer |

## Phase B: results
The submitted model (#055) has **60,659 parameters**, 6.16x fewer than the original, and is about
1.7x faster on CPU. On regions it never saw in training (Chile, Switzerland, Italy, Japan) it detects
99.5-100% of events. Its main weakness is distant (teleseismic) events: 74% detected at threshold 0.3,
and 57% when the training was repeated.

- Project book: [`docs/Project_Book_Phase_B.pdf`](docs/Project_Book_Phase_B.pdf)
- Start here: [`stage_b/README.md`](stage_b/README.md)
- Install and run the demo: [`stage_b/INSTALL.md`](stage_b/INSTALL.md)
- Findings: [English](stage_b/FINDINGS.md) · [Hebrew](stage_b/FINDINGS_HE.md) · [how the research progressed (Hebrew)](stage_b/STORY_HE.md)
- Submitted model: [`student_model.h5`](stage_b/experiments/flagship_shiftaug_scratch_500k/student_model.h5)
- [Summary deck](stage_b/docs/project_summary_deck_he.pdf) · [explainer video](stage_b/docs/system_explainer_he.mp4) (Hebrew)
- Live demo: https://eqt-live-6nkkumst7q-uc.a.run.app

## Baseline Experiment (Phase A)
A validation run of the pretrained EQTransformer on 100 STEAD sample recordings:
- Detected **99/100** seismic events
- Model size: **373,495 parameters (~1.4 MB)**
- Establishes the reference baseline for compression experiments

## Tools & Technologies
Python · TensorFlow / Keras · EQTransformer · Google Colab · Git

## Status
Phase A and the Phase B framework, experiments and submitted model are complete.
Open: repeating the ablations and the alpha sweep with shift augmentation.
