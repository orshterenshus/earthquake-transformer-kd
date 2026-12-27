"""Extract a small sample of a SeisBench dataset for scripts/demo.py.

Needs that dataset in the SeisBench cache (SEISBENCH_CACHE_ROOT). Run once:
    python scripts/make_sample.py ETHZ
Writes samples/<dataset>_sample.npz (200 traces, float16). The shipped sample
is ETHZ (Swiss Seismological Service), never seen in training; STEAD traces
from the held-out pool work the same way (python scripts/make_sample.py STEAD).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kd_framework.data import SeismicData  # noqa: E402

N = 200
name = sys.argv[1] if len(sys.argv) > 1 else "ETHZ"
cfg = {"data": {"dataset": name, "n_train": 500000, "n_val": 10000, "seed": 42}}
data = SeismicData(cfg)
if name == "STEAD":
    idx = data.test_indices()[:N]          # never used in training
else:
    idx = np.random.default_rng(0).choice(len(data.dataset), N, replace=False)
waves, det, p, s = data.batch(idx)
os.makedirs("samples", exist_ok=True)
np.savez_compressed(f"samples/{name.lower()}_sample.npz", waves=waves.astype(np.float16),
                    det=det.astype(np.float16), p=p.astype(np.float16),
                    s=s.astype(np.float16))
print(f"saved {N} traces, {int((det.max(axis=(1, 2)) > 0.5).sum())} with an earthquake")
