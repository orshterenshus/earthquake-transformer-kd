"""Why does distilling from the corrected teacher hurt P-picking?

#046/#047 (corrected teacher) lose ~8 points of P picks within ±100 ms vs #039
(pre-fix teacher), while S improves. On the held-out events this compares the
teacher, #039 and #046/#047 on:
  - signed P error (pred - label): systematic early/late shift?
  - P peak height and curve width (samples >= half max) vs the training label
  - where the bad (>100 ms) picks land: near the true P, or on another arrival
"""
import json
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

N_EVENTS, BATCH, SAMPLE_MS = 800, 100, 10.0
STUDENTS = {
    "#039 old teacher": "experiments/flagship_v2_res2/student_model.h5",
    "#046 corrected": "experiments/flagship_v2_res2_fixedteacher/student_model.h5",
    "#047 corrected": "experiments/flagship_v2_res2_fixedteacher_rep2/student_model.h5",
}


def width(curves):
    """Samples at or above half of each curve's own maximum."""
    return (curves >= curves.max(axis=1, keepdims=True) / 2).sum(axis=1)


def main():
    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    from tensorflow.keras.models import load_model
    from kd_framework.teacher import load_teacher
    from kd_framework.data import SeismicData

    cfg = yaml.safe_load(open("config/flagship_final_500k.yaml", encoding="utf-8"))
    data = SeismicData(cfg)
    cat = data.dataset.metadata["trace_category"].values
    rng = np.random.default_rng(999)              # same events as eval_accuracy
    pool = np.array(data.test_indices())
    ev = rng.permutation(pool[cat[pool] == "earthquake_local"])[:N_EVENTS]

    yp_all, ys_all, waves_idx = [], [], []
    for lo in range(0, len(ev), BATCH):
        _, _, yp, ys = data.batch([int(i) for i in ev[lo:lo + BATCH]])
        yp_all.append(yp[..., 0]); ys_all.append(ys[..., 0])
    yp_all, ys_all = np.concatenate(yp_all), np.concatenate(ys_all)
    has_p = yp_all.max(axis=1) > 0.5
    p_true = yp_all.argmax(axis=1)
    s_true = ys_all.argmax(axis=1)

    models = {"teacher (corrected)": load_teacher(cfg["teacher"]["model_path"])}
    models.update({k: load_model(v) for k, v in STUDENTS.items()})

    curves = {}
    for tag, m in models.items():
        P = []
        for lo in range(0, len(ev), BATCH):
            w, *_ = data.batch([int(i) for i in ev[lo:lo + BATCH]])
            _, p, _ = m(tf.constant(w), training=False)
            P.append(p.numpy()[..., 0])
        curves[tag] = np.concatenate(P)[has_p]

    pt, st = p_true[has_p], s_true[has_p]
    teacher_peak = curves["teacher (corrected)"].argmax(axis=1)
    report = {"label_width_samples": float(np.median(width(yp_all[has_p])))}
    for tag, c in curves.items():
        pred = c.argmax(axis=1)
        err = (pred - pt) * SAMPLE_MS
        bad = np.abs(err) > 100
        r = {
            "P_within_100ms_pct": round(float((~bad).mean() * 100), 1),
            "median_signed_err_ms": float(np.median(err)),
            "mean_signed_err_ms_good_picks": round(float(err[~bad].mean()), 1),
            "bad_picks": int(bad.sum()),
            "bad_early_pct": round(float((err[bad] < 0).mean() * 100), 1) if bad.any() else None,
            "bad_near_S_pct": round(float((np.abs(pred[bad] - st[bad]) <= 50).mean() * 100), 1) if bad.any() else None,
            "peak_height_median": round(float(np.median(c.max(axis=1))), 3),
            "curve_width_median_samples": float(np.median(width(c))),
            "agrees_with_teacher_peak_pct": round(float((np.abs(pred - teacher_peak) <= 10).mean() * 100), 1),
        }
        report[tag] = r
        print(f"{tag}: {r}", flush=True)

    with open("experiments/diagnose_p.json", "w") as f:
        json.dump(report, f, indent=2)
    print("saved -> experiments/diagnose_p.json")


if __name__ == "__main__":
    main()
