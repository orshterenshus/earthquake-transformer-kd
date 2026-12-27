# eval_accuracy's own STEAD set (seed 999): noise false alarms by threshold + S tail on its 800 events
import sys, os, json, numpy as np, yaml
sys.path.insert(0, os.getcwd()); sys.argv = ["x"]
import scripts.analyze_misses as A
import tensorflow as tf
for g in tf.config.list_physical_devices("GPU"): tf.config.experimental.set_memory_growth(g, True)
from tensorflow.keras.models import load_model
from kd_framework.teacher import load_teacher
from kd_framework.data import SeismicData
cfg = yaml.safe_load(open("config/flagship_shiftaug_scratch_500k.yaml", encoding="utf-8"))
models = {"teacher": load_teacher(cfg["teacher"]["model_path"])}
models.update({k: load_model(f"experiments/{v}/student_model.h5") for k, v in A.STUDENTS.items()})
c = dict(cfg); c["data"] = dict(cfg["data"]); c["data"].update(n_train=10, n_val=10, augment_shift=0.0)
data = SeismicData(c); md = data.dataset.metadata; cat = md["trace_category"].values
rng = np.random.default_rng(999); pool = np.array(data.test_indices())
ev_idx = rng.permutation(pool[cat[pool] == "earthquake_local"])[:800]; no_idx = rng.permutation(pool[cat[pool] == "noise"])[:800]
def get(idx):
    out = [data.batch([int(i) for i in idx[lo:lo+100]]) for lo in range(0, len(idx), 100)]
    return [np.concatenate([o[j] for o in out]) for j in range(4)]
Wn = get(no_idx)[0]; We, _, YP, YS = get(ev_idx); YS = YS[..., 0]
r = {"noise_false_alarm_by_threshold": {}, "S": {}}
has_s = YS.max(1) > 0.5; dist = md["source_distance_km"].to_numpy(float)[ev_idx][has_s]
for k, m in models.items():
    Dn = next(iter(A.predict(m, Wn))).max(1)
    r["noise_false_alarm_by_threshold"][k] = {str(t): round(float((Dn >= t).mean()), 4) for t in (0.1, 0.2, 0.3, 0.5)}
    _, _, S = A.predict(m, We); e = np.abs(S[has_s].argmax(1) - YS[has_s].argmax(1)) * 10.0; b = e > 500
    r["S"][k] = {"n": int(has_s.sum()), "mae": round(float(e.mean()), 1), "n_over_500": int(b.sum()),
                 "mae_without_over_500": round(float(e[~b].mean()), 1), "median_dist_big": round(float(np.median(dist[b])), 1) if b.any() else None,
                 "big_idx": np.where(b)[0].tolist()}
t, s = set(r["S"]["teacher"].pop("big_idx")), set(r["S"]["#055"].pop("big_idx")); r["S"]["#050"].pop("big_idx")
r["S"]["#055_big_also_teacher_big"] = len(t & s)
print(json.dumps(r, indent=1)); json.dump(r, open("experiments/miss_analysis_evalset.json", "w"), indent=2)
