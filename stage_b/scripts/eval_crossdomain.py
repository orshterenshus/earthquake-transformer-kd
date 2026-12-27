"""Cross-domain evaluation on correctly windowed data, all models in one pass.

Replaces the numbers of eval_multidomain.py for the labeled domains: until
2026-12-06 the loader squeezed non-STEAD traces to 6000 samples instead of
cutting a 60 s window at 100 Hz (see kd_framework/data.py). Reports robust
pick metrics (median, % within 0.1 / 0.5 s) next to MAE.

    python scripts/eval_crossdomain.py --students run_a run_b ...
"""
import argparse
import json
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DOMAINS = ["STEAD", "Iquique", "ETHZ", "GEOFON", "InstanceCounts"]
N, BATCH, DET_THRESHOLD = 800, 100, 0.3


def pick_stats(pred, label):
    m = label.max(axis=1) > 0.5
    if m.sum() == 0:
        return None
    e = np.abs(pred[m].argmax(1) - label[m].argmax(1)) * 10.0
    return {"n": int(m.sum()), "median_ms": float(np.median(e)), "mae_ms": round(float(e.mean()), 1),
            "within_100ms_pct": round(float((e <= 100).mean() * 100), 1),
            "within_500ms_pct": round(float((e <= 500).mean() * 100), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--students", nargs="+", required=True)
    ap.add_argument("--config", default="config/flagship_final_500k.yaml")
    ap.add_argument("--out", default="experiments/crossdomain_fixed.json")
    args = ap.parse_args()

    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    from tensorflow.keras.models import load_model
    from kd_framework.teacher import load_teacher
    from kd_framework.data import SeismicData

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    models = {"teacher": load_teacher(cfg["teacher"]["model_path"])}
    models.update({s: load_model(f"experiments/{s}/student_model.h5") for s in args.students})

    report = {}
    for name in DOMAINS:
        c = dict(cfg); c["data"] = dict(cfg["data"])
        c["data"].update(dataset=name, n_train=10, n_val=10, augment_shift=0.0)
        data = SeismicData(c)
        idx = data.test_indices()[:N] if name == "STEAD" else [int(i) for i in data._order[:N]]
        W, YD, YP, YS = [], [], [], []
        for lo in range(0, len(idx), BATCH):
            w, yd, yp, ys = data.batch(idx[lo:lo + BATCH])
            W.append(w); YD.append(yd[..., 0]); YP.append(yp[..., 0]); YS.append(ys[..., 0])
        W, YD, YP, YS = map(np.concatenate, (W, YD, YP, YS))
        ev = YD.max(axis=1) > 0.5
        report[name] = {"n_events": int(ev.sum())}
        for tag, m in models.items():
            D, P, S = [], [], []
            for lo in range(0, len(W), BATCH):
                d, p, s = m(tf.constant(W[lo:lo + BATCH]), training=False)
                D.append(d.numpy()[..., 0]); P.append(p.numpy()[..., 0]); S.append(s.numpy()[..., 0])
            D, P, S = map(np.concatenate, (D, P, S))
            r = {"detection_recall": round(float((D[ev].max(1) >= DET_THRESHOLD).mean()), 4),
                 "P": pick_stats(P, YP), "S": pick_stats(S, YS)}
            report[name][tag] = r
            print(name, tag, json.dumps(r), flush=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
