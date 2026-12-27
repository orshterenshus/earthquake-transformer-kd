"""Complete accuracy metrics — the percentage-based evaluation.

Closes three measurement gaps:
  1. False alarms: precision / recall / F1 using REAL NOISE traces (STEAD noise)
  2. Pick success rates: % of picks within tolerance windows (±0.1s, ±0.5s)
  3. CPU inference latency (the edge-deployment number; GPU measured elsewhere)

Usage:
    python scripts/eval_accuracy.py --student experiments/<run>/student_model.h5
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DET_THRESHOLD = 0.3
BATCH = 100
N_EVENTS = 800
N_NOISE = 800
SAMPLE_MS = 10.0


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
    teacher = load_teacher(cfg["teacher"]["model_path"])
    student = load_model(args.student)
    pair = [("teacher", teacher), ("student", student)]

    # ---------- build a balanced event/noise test set from STEAD ----------
    c = dict(cfg); c["data"] = dict(cfg["data"])
    c["data"]["n_train"] = 10; c["data"]["n_val"] = 10
    data = SeismicData(c)
    md = data.dataset.metadata
    cat = md["trace_category"].values
    rng = np.random.default_rng(999)  # fixed, unused-elsewhere seed
    pool = np.array(data.test_indices())          # never seen in training
    event_idx = rng.permutation(pool[cat[pool] == "earthquake_local"])[:N_EVENTS]
    noise_idx = rng.permutation(pool[cat[pool] == "noise"])[:N_NOISE]
    print(f"test set: {len(event_idx)} events + {len(noise_idx)} noise traces")

    report = {"student_model": args.student, "n_events": int(len(event_idx)),
              "n_noise": int(len(noise_idx)), "det_threshold": DET_THRESHOLD}

    for tag, model in pair:
        # --- detection over events (TP/FN) and noise (FP/TN) ---
        tp = fn = fp = tn = 0
        p_err, s_err = [], []
        for pool, is_event in ((event_idx, True), (noise_idx, False)):
            for lo in range(0, len(pool), BATCH):
                idx = [int(i) for i in pool[lo:lo + BATCH]]
                waves, y_det, y_p, y_s = data.batch(idx)
                det, p_out, s_out = model(tf.constant(waves), training=False)
                fired = det.numpy()[..., 0].max(axis=1) >= DET_THRESHOLD
                if is_event:
                    tp += int(fired.sum()); fn += int((~fired).sum())
                    # pick errors on labeled events
                    for arr, y, errs in ((p_out.numpy()[..., 0], y_p[..., 0], p_err),
                                         (s_out.numpy()[..., 0], y_s[..., 0], s_err)):
                        mask = y.max(axis=1) > 0.5
                        if mask.sum():
                            e = np.abs(arr[mask].argmax(axis=1) - y[mask].argmax(axis=1))
                            errs.extend((e * SAMPLE_MS).tolist())
                else:
                    fp += int(fired.sum()); tn += int((~fired).sum())

        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        p_err, s_err = np.array(p_err), np.array(s_err)

        report[tag] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "false_alarm_rate": round(fp / max(fp + tn, 1), 4),
            "P_mae_ms": round(float(p_err.mean()), 1) if len(p_err) else None,
            "S_mae_ms": round(float(s_err.mean()), 1) if len(s_err) else None,
            "P_within_100ms_pct": round(float((p_err <= 100).mean() * 100), 1),
            "P_within_500ms_pct": round(float((p_err <= 500).mean() * 100), 1),
            "S_within_100ms_pct": round(float((s_err <= 100).mean() * 100), 1),
            "S_within_500ms_pct": round(float((s_err <= 500).mean() * 100), 1),
        }
        print(f"\n{tag}: {json.dumps(report[tag], indent=2)}")

    # ---------- CPU latency ----------
    print("\nCPU latency benchmark (batch of 100)...")
    with tf.device("/CPU:0"):
        waves, _, _, _ = data.batch([int(i) for i in event_idx[:100]])
        x = tf.constant(waves)
        for tag, model in pair:
            model(x[:4], training=False)  # warm-up
            times = []
            for _ in range(3):
                t0 = time.time(); model(x, training=False)
                times.append(time.time() - t0)
            ms = float(np.median(times)) / len(waves) * 1000
            report[tag]["cpu_ms_per_trace"] = round(ms, 2)
            print(f"  {tag}: {ms:.2f} ms/trace (CPU)")

    tag = os.path.basename(os.path.dirname(args.student))
    out = f"experiments/accuracy_{tag}.json"
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
