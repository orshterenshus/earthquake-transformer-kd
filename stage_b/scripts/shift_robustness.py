"""Position-prior check: are picks tied to where STEAD puts the arrivals?

STEAD cuts its windows so that most P arrivals sit on round sample positions
(multiples of 100, 4-9 s into the trace). This evaluates models on held-out
STEAD events as stored, and again after rolling each trace by a random offset,
which moves the arrivals to arbitrary positions without changing the waveform.

    python scripts/shift_robustness.py --students run_a run_b ...
"""
import argparse
import json
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

N_EVENTS, BATCH = 800, 100


def roll_batch(arrs, shifts):
    return [np.stack([np.roll(a[i], shifts[i], axis=0) for i in range(len(shifts))]) for a in arrs]


def score(pred, label):
    m = label.max(axis=1) > 0.5
    e = np.abs(pred[m].argmax(1) - label[m].argmax(1)) * 10.0
    return {"median_ms": float(np.median(e)), "mae_ms": round(float(e.mean()), 1),
            "within_100ms_pct": round(float((e <= 100).mean() * 100), 1),
            "within_500ms_pct": round(float((e <= 500).mean() * 100), 1),
            "pred_on_round_100_pct": round(float((pred[m].argmax(1) % 100 == 0).mean() * 100), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--students", nargs="+", required=True)
    ap.add_argument("--config", default="config/flagship_final_500k.yaml")
    ap.add_argument("--out", default="experiments/shift_robustness.json")
    args = ap.parse_args()

    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    from tensorflow.keras.models import load_model
    from kd_framework.teacher import load_teacher
    from kd_framework.data import SeismicData

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    data = SeismicData(cfg)
    cat = data.dataset.metadata["trace_category"].values
    rng = np.random.default_rng(999)              # same events as eval_accuracy
    pool = np.array(data.test_indices())
    ev = rng.permutation(pool[cat[pool] == "earthquake_local"])[:N_EVENTS]

    W, YP, YS = [], [], []
    for lo in range(0, N_EVENTS, BATCH):
        w, _, yp, ys = data.batch([int(i) for i in ev[lo:lo + BATCH]])
        W.append(w); YP.append(yp[..., 0]); YS.append(ys[..., 0])
    W, YP, YS = np.concatenate(W), np.concatenate(YP), np.concatenate(YS)
    p_true = YP.argmax(1)
    report = {"label_P_on_round_100_pct": round(float((p_true % 100 == 0).mean() * 100), 1)}

    # roll so the event stays in one piece and P lands at an arbitrary sample
    srng = np.random.default_rng(7)
    s_true = np.where(YS.max(1) > 0.5, YS.argmax(1), p_true + 500)
    shifts = np.array([int(srng.integers(-(p - 150), max(6000 - s - 400, 1))) for p, s in zip(p_true, s_true)])
    Wr, YPr, YSr = roll_batch([W, YP, YS], shifts)
    report["rolled_label_P_on_round_100_pct"] = round(float((YPr.argmax(1) % 100 == 0).mean() * 100), 1)

    models = {"teacher": load_teacher(cfg["teacher"]["model_path"])}
    models.update({s: load_model(f"experiments/{s}/student_model.h5") for s in args.students})
    for name, m in models.items():
        r = {}
        for tag, w, yp, ys in (("as_stored", W, YP, YS), ("rolled", Wr, YPr, YSr)):
            P, S = [], []
            for lo in range(0, N_EVENTS, BATCH):
                _, p, s = m(tf.constant(w[lo:lo + BATCH]), training=False)
                P.append(p.numpy()[..., 0]); S.append(s.numpy()[..., 0])
            r[tag] = {"P": score(np.concatenate(P), yp), "S": score(np.concatenate(S), ys)}
        report[name] = r
        print(name, json.dumps(r), flush=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print("labels", report["label_P_on_round_100_pct"], report["rolled_label_P_on_round_100_pct"])
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
