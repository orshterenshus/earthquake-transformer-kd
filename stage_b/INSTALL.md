# Installation and running

Three levels, from no installation to full reproduction. Each level builds on the previous one.

| Level | What you get | Time | Needs |
|---|---|---|---|
| **A. Look only** | the models running on real earthquakes in a browser | 0 min | a browser |
| **B. Run the models** | teacher vs. the submitted student (#055) on 200 bundled traces, numbers + plot | ~15 min | conda, ~3 GB disk |
| **C. Reproduce** | training and every evaluation table | days | NVIDIA GPU, 90–300 GB of datasets |

---

## A. Look only — EQT-Live

**https://eqt-live-6nkkumst7q-uc.a.run.app**

A live site that pulls recent earthquakes from public seismic networks and runs both the teacher and
the submitted student (#055) on the recordings, side by side. Source: github.com/orshterenshus/eqt-live.

---

## B. Run the models on a bundled sample

Tested on Windows 11. Linux/macOS work the same way (CPU only on macOS).

1. Install **Miniconda**: https://docs.conda.io/en/latest/miniconda.html
2. Open *Anaconda Prompt* (Windows) or a terminal, go to this folder and create the environment:

   ```bash
   cd stage_b
   conda env create -f environment.yml
   conda activate eqt-kd
   ```

   This installs Python 3.9, TensorFlow 2.10 and the CUDA 11.2 libraries (used only if an NVIDIA GPU
   is present; otherwise everything runs on the CPU).

3. Run the demo:

   ```bash
   python scripts/demo.py
   ```

   Expected output (200 traces from the Swiss ETHZ network, never seen in training):

   ```
   model                     params  time/trace
   Teacher (EQTransformer)   373,495     ~10 ms   detection 100.0%   P within 0.1 s  35.4%   S within 0.1 s  78.9%
   Student #055               60,659      ~7 ms   detection  99.5%   P within 0.1 s  80.2%   S within 0.1 s  75.8%
   ```

   Times depend on the machine. It also writes `demo_output.png`: one trace with the three output
   curves (detection, P, S) of each model and the analyst's picks.

A second sample, 200 held-out STEAD traces (USA, the training dataset's own distribution, P at its
usual fixed positions), runs with `python scripts/demo.py --sample samples/stead_sample.npz`: there the
teacher leads (P within 0.1 s 96% vs 89%), which is the STEAD position effect described in FINDINGS §0a.

The models are in the folder: the teacher at `models/teacher/EqT_original_model.h5`, the student at
`experiments/flagship_shiftaug_scratch_500k/student_model.h5`. The teacher's custom Keras layers are
included (`kd_framework/eqt_layers.py`, MIT licence, from github.com/smousavi05/EQTransformer), so the
EQTransformer repository is not needed.

---

## C. Full reproduction

### Datasets

The datasets are not included (90–300 GB). They are downloaded through **SeisBench** into a cache folder;
set its location before anything else:

```bash
# Windows (Anaconda Prompt)
set SEISBENCH_CACHE_ROOT=D:\seisbench
# Linux / macOS
export SEISBENCH_CACHE_ROOT=/data/seisbench
```

| Dataset | Size | Used for |
|---|---|---|
| STEAD | ~86 GB | training + held-out test |
| Iquique (Chile) | ~5 GB | cross-domain test |
| ETHZ (Switzerland) | ~22 GB | cross-domain test |
| GEOFON (global, teleseismic) | ~26 GB | cross-domain test |
| InstanceCounts (Italy) | ~168 GB | cross-domain test |
| K-NET (Japan) | manual | cross-domain test; needs an NIED account; set `KNET_ROOT` to the extracted ASCII folder |

On Linux/macOS the first `seisbench.data.STEAD()` call downloads the dataset automatically. **On Windows**
SeisBench's downloader builds URLs with a backslash and fails; download in a separate Python 3.11
environment with `seisbench>=0.12` (for example `python -c "import seisbench.data as d; d.STEAD()"`)
into the same `SEISBENCH_CACHE_ROOT`. The `eqt-kd` environment then reads the cache.

### Train the submitted model (#055)

```bash
copy config\flagship_shiftaug_scratch_500k.yaml config\my_run.yaml
:: in my_run.yaml set experiment_name: my_run, so the submitted model is not overwritten
python scripts/train.py --config config/my_run.yaml
```

About 20 hours on an RTX 3090 (500,000 traces × 12 epochs). Output goes to
`experiments/my_run/` (`student_model.h5`, `history.json`, `evaluation.json`),
and a row is appended to `EXPERIMENT_LOG.md`. A checkpoint is saved after every epoch, so
running the same command again after an interruption continues from the last completed epoch.

### Reproduce the result tables

Each script writes a JSON file to `experiments/`. The sections refer to `FINDINGS.md`.

| Command | Result | FINDINGS |
|---|---|---|
| `python scripts/shift_robustness.py --students flagship_shiftaug_scratch_500k` | P/S on STEAD as stored vs. arrivals at arbitrary positions | §0a, §0g |
| `python scripts/eval_crossdomain.py --students flagship_shiftaug_scratch_500k` | detection + P/S in Chile, Switzerland, Italy, GEOFON | §0b, §0g |
| `python scripts/eqt_style_detection.py --student experiments/flagship_shiftaug_scratch_500k/student_model.h5 --config config/flagship_shiftaug_scratch_500k.yaml` | false alarms under EQTransformer's own event rule | §0c |
| `python scripts/threshold_sweep.py --student experiments/flagship_shiftaug_scratch_500k/student_model.h5 --config config/flagship_shiftaug_scratch_500k.yaml` | precision–recall vs. threshold | §1 |
| `python scripts/eval_knet.py --student experiments/flagship_shiftaug_scratch_500k/student_model.h5 --config config/flagship_shiftaug_scratch_500k.yaml` | K-NET (Japan) detection + agreement | §0b |

Every other experiment has its own file in `config/`; run it the same way with `train.py`.
