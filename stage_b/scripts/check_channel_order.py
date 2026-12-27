"""Teacher-input check: how much did each pipeline issue cost the teacher?

Two issues were found in how the teacher was run (2026-10-07):
  1. channel order — EQTransformer expects E,N,Z; the pipeline fed Z,N,E.
  2. stochasticity — EQTransformer keeps dropout active at inference.
This evaluates the teacher in all four combinations, plus the student, on the
same held-out STEAD events and noise traces.
"""
import json
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

N_EVENTS, N_NOISE, BATCH, SAMPLE_MS = 800, 800, 100, 10.0
STUDENT = "experiments/flagship_final_500k/student_model.h5"


def evaluate(model, data, ev, no, tf):
    ev_peak, no_peak, p_err, s_err = [], [], [], []
    for pool_idx, is_ev in ((ev, True), (no, False)):
        for lo in range(0, len(pool_idx), BATCH):
            w, yd, yp, ys = data.batch([int(i) for i in pool_idx[lo:lo + BATCH]])
            d, p, s = model(tf.constant(w), training=False)
            peaks = d.numpy()[..., 0].max(axis=1)
            (ev_peak if is_ev else no_peak).extend(peaks.tolist())
            if is_ev:
                for arr, y, errs in ((p.numpy()[..., 0], yp[..., 0], p_err),
                                     (s.numpy()[..., 0], ys[..., 0], s_err)):
                    m = y.max(axis=1) > 0.5
                    errs.extend((np.abs(arr[m].argmax(1) - y[m].argmax(1)) * SAMPLE_MS).tolist())
    ev_peak, no_peak = np.array(ev_peak), np.array(no_peak)
    r = {"recall@0.3": round(float((ev_peak >= 0.3).mean()), 4)}
    r.update({f"false_alarm@{t}": round(float((no_peak >= t).mean()), 4) for t in (0.3, 0.5, 0.9)})
    r["P_mae_ms"] = round(float(np.mean(p_err)), 1)
    r["S_mae_ms"] = round(float(np.mean(s_err)), 1)
    r["P_within_100ms_pct"] = round(float((np.array(p_err) <= 100).mean() * 100), 1)
    r["S_within_100ms_pct"] = round(float((np.array(s_err) <= 100).mean() * 100), 1)
    return r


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
    rng = np.random.default_rng(999)              # same pool as eval_accuracy
    pool = np.array(data.test_indices())
    ev = rng.permutation(pool[cat[pool] == "earthquake_local"])[:N_EVENTS]
    no = rng.permutation(pool[cat[pool] == "noise"])[:N_NOISE]
    mp = cfg["teacher"]["model_path"]

    variants = [
        ("teacher_legacy (ZNE, stochastic) [#001-#045]", dict(reorder_channels=False, deterministic=False)),
        ("teacher ZNE, deterministic",                    dict(reorder_channels=False, deterministic=True)),
        ("teacher ENZ, stochastic",                       dict(reorder_channels=True,  deterministic=False)),
        ("teacher_fixed (ENZ, deterministic)",            dict(reorder_channels=True,  deterministic=True)),
    ]
    report = {}
    for name, kw in variants:
        report[name] = evaluate(load_teacher(mp, **kw), data, ev, no, tf)
        print(f"{name}: {report[name]}", flush=True)
    report["student (flagship_final_500k)"] = evaluate(load_model(STUDENT), data, ev, no, tf)
    print(f"student: {report['student (flagship_final_500k)']}", flush=True)

    with open("experiments/teacher_input_check.json", "w") as f:
        json.dump(report, f, indent=2)
    print("saved -> experiments/teacher_input_check.json")


if __name__ == "__main__":
    main()
