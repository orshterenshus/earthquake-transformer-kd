"""Detection threshold sweep — precision/recall/F1 vs threshold.

Answers the precision=0.68@0.3 finding: sweeping the detection threshold
produces the full precision-recall trade-off and the F1-optimal operating
point. No training — pure inference on a balanced STEAD event/noise set.

Usage:
    python scripts/threshold_sweep.py --student experiments/<run>/student_model.h5
"""
import argparse
import json
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BATCH = 100
N_EVENTS = 800
N_NOISE = 800
THRESHOLDS = [round(0.1 * i, 1) for i in range(1, 10)]  # 0.1 .. 0.9


def peak_probs(model, data, idx):
    import tensorflow as tf
    peaks = []
    for lo in range(0, len(idx), BATCH):
        waves, _, _, _ = data.batch([int(i) for i in idx[lo:lo + BATCH]])
        det, _, _ = model(tf.constant(waves), training=False)
        peaks.extend(det.numpy()[..., 0].max(axis=1).tolist())
    return np.array(peaks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--config", default="config/flagship_v2_res2.yaml")
    args = ap.parse_args()

    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    from tensorflow.keras.models import load_model
    from kd_framework.teacher import load_teacher
    from kd_framework.data import SeismicData

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    c = dict(cfg); c["data"] = dict(cfg["data"]); c["data"]["n_train"] = 10; c["data"]["n_val"] = 10
    data = SeismicData(c)
    md = data.dataset.metadata
    cat = md["trace_category"].values
    rng = np.random.default_rng(999)
    pool = np.array(data.test_indices())          # never seen in training
    event_idx = rng.permutation(pool[cat[pool] == "earthquake_local"])[:N_EVENTS]
    noise_idx = rng.permutation(pool[cat[pool] == "noise"])[:N_NOISE]

    student = load_model(args.student)
    teacher = load_teacher(cfg["teacher"]["model_path"])

    report = {"student_model": args.student, "thresholds": THRESHOLDS, "curves": {}}
    for tag, model in (("student", student), ("teacher", teacher)):
        ev_peaks = peak_probs(model, data, event_idx)
        no_peaks = peak_probs(model, data, noise_idx)
        rows = []
        best = None
        for thr in THRESHOLDS:
            tp = int((ev_peaks >= thr).sum()); fn = len(ev_peaks) - tp
            fp = int((no_peaks >= thr).sum()); tn = len(no_peaks) - fp
            prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
            f1 = 2 * prec * rec / max(prec + rec, 1e-9)
            row = {"threshold": thr, "precision": round(prec, 4),
                   "recall": round(rec, 4), "f1": round(f1, 4),
                   "false_alarm_rate": round(fp / max(fp + tn, 1), 4)}
            rows.append(row)
            if best is None or f1 > best["f1"]:
                best = row
        report["curves"][tag] = {"sweep": rows, "best_f1_operating_point": best}
        print(f"\n=== {tag} ===")
        for r in rows:
            print(f"  thr={r['threshold']}: P={r['precision']:.3f} R={r['recall']:.3f} "
                  f"F1={r['f1']:.3f} FA={r['false_alarm_rate']:.3f}")
        print(f"  BEST F1: thr={best['threshold']} "
              f"(P={best['precision']} R={best['recall']} F1={best['f1']})")

    out = "experiments/threshold_sweep.json"
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
