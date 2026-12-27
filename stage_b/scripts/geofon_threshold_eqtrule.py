# GEOFON recall vs STEAD-noise false alarms under the EQT P|S rule, at lower detection thresholds
import sys, os, json, numpy as np, yaml
sys.path.insert(0, os.getcwd()); sys.argv = ["x"]
import scripts.analyze_misses as A
from scripts.eqt_style_detection import is_event
import tensorflow as tf
for g in tf.config.list_physical_devices("GPU"): tf.config.experimental.set_memory_growth(g, True)
from tensorflow.keras.models import load_model
from kd_framework.teacher import load_teacher
from kd_framework.data import SeismicData
cfg = yaml.safe_load(open("config/flagship_shiftaug_scratch_500k.yaml", encoding="utf-8"))
models = {"teacher": load_teacher(cfg["teacher"]["model_path"])}
models.update({k: load_model(f"experiments/{v}/student_model.h5") for k, v in A.STUDENTS.items()})
Wg, YD, _, _, _ = A.load(cfg, "GEOFON"); Wg = Wg[YD.max(1) > 0.5]
c = dict(cfg); c["data"] = dict(cfg["data"]); c["data"].update(n_train=10, n_val=10, augment_shift=0.0)
data = SeismicData(c); cat = data.dataset.metadata["trace_category"].values
rng = np.random.default_rng(999); pool = np.array(data.test_indices())
rng.permutation(pool[cat[pool] == "earthquake_local"]); no_idx = rng.permutation(pool[cat[pool] == "noise"])[:800]
Wn = np.concatenate([data.batch([int(i) for i in no_idx[lo:lo+100]])[0] for lo in range(0, 800, 100)])
r = {}
for k, m in models.items():
    og, on = list(A.predict(m, Wg)), list(A.predict(m, Wn))
    for t in (0.1, 0.2, 0.3, 0.5):
        rec = np.mean([is_event(og[0][i], og[1][i], og[2][i], t, "P|S") for i in range(len(Wg))])
        fa = np.mean([is_event(on[0][i], on[1][i], on[2][i], t, "P|S") for i in range(len(Wn))])
        r[f"{k}|{t}"] = {"geofon_recall": round(float(rec), 3), "stead_noise_false_alarm": round(float(fa), 4)}
        print(k, t, r[f"{k}|{t}"], flush=True)
json.dump(r, open("experiments/geofon_threshold_eqtrule.json", "w"), indent=2)
