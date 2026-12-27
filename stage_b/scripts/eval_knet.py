"""Cross-domain evaluation: teacher and student on STEAD (in-domain) and
K-NET (out-of-domain). Produces the thesis 2x2 table.

Usage (after the flagship student exists):
    python scripts/eval_knet.py --student experiments/flagship_full/student_model.h5
"""
import argparse
import json
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

KNET_ROOT = os.environ.get("KNET_ROOT", r"E:\seisbench\knet_extracted\selecteddata\knet\ascii")
DET_THRESHOLD = 0.3
BATCH = 100


def detection_stats(model, waves, threshold=DET_THRESHOLD):
    """Fraction of records where the detection curve exceeds threshold,
    plus mean peak detection probability."""
    import tensorflow as tf
    det, _, _ = model(tf.constant(waves), training=False)
    peaks = det.numpy()[..., 0].max(axis=1)
    return float((peaks >= threshold).mean()), float(peaks.mean())


def agreement(teacher, student, waves):
    import tensorflow as tf
    t = teacher(tf.constant(waves), training=False)
    s = student(tf.constant(waves), training=False)
    return {name: float(np.mean((ti.numpy() - si.numpy()) ** 2))
            for name, ti, si in zip(("det", "P", "S"), t, s)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--student", required=True)
    parser.add_argument("--config", default="config/flagship_full.yaml")
    parser.add_argument("--n_knet", type=int, default=900)
    parser.add_argument("--n_stead", type=int, default=900)
    args = parser.parse_args()

    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    from tensorflow.keras.models import load_model

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    from kd_framework.teacher import load_teacher
    from kd_framework.data import SeismicData
    from kd_framework.knet import KNetData
    from kd_framework import evaluate

    print("Loading models...")
    teacher = load_teacher(cfg["teacher"]["model_path"])
    student = load_model(args.student)
    print(f"teacher {teacher.count_params():,} | student {student.count_params():,}")

    # ---------- STEAD (in-domain, labeled) ----------
    print("\n=== STEAD (in-domain) ===")
    stead = SeismicData(cfg)
    # held-out slice: comes after train+val in the seeded shuffle
    start = stead.n_train + stead.n_val
    test_idx = [int(i) for i in stead._order[start:start + args.n_stead]]
    results = {"stead": {}, "knet": {}}
    for name, model in (("teacher", teacher), ("student", student)):
        rec_sum, mae_p, mae_s, n = 0.0, [], [], 0
        for lo in range(0, len(test_idx), BATCH):
            idx = test_idx[lo:lo + BATCH]
            waves, y_det, y_p, y_s = stead.batch(idx)
            r = evaluate.detection_recall(model, waves, y_det, DET_THRESHOLD)
            m = evaluate.pick_mae_ms(model, waves, y_p, y_s)
            if r is not None:
                rec_sum += r * len(idx); n += len(idx)
            if m["P"] is not None: mae_p.append(m["P"])
            if m["S"] is not None: mae_s.append(m["S"])
        results["stead"][name] = {
            "detection_recall": round(rec_sum / max(n, 1), 4),
            "P_mae_ms": round(float(np.mean(mae_p)), 1) if mae_p else None,
            "S_mae_ms": round(float(np.mean(mae_s)), 1) if mae_s else None,
        }
        print(name, results["stead"][name])

    # ---------- K-NET (out-of-domain, unlabeled) ----------
    print("\n=== K-NET (cross-domain) ===")
    knet = KNetData(KNET_ROOT)
    n_knet = min(args.n_knet, len(knet))
    det_rates, det_peaks, agree = {}, {}, []
    for name, model in (("teacher", teacher), ("student", student)):
        rates, peaks = [], []
        for lo in range(0, n_knet, BATCH):
            waves = knet.batch(list(range(lo, min(lo + BATCH, n_knet))))
            rate, peak = detection_stats(model, waves)
            rates.append(rate * len(waves)); peaks.append(peak * len(waves))
        results["knet"][name] = {
            "detection_rate": round(sum(rates) / n_knet, 4),
            "mean_peak_prob": round(sum(peaks) / n_knet, 4),
        }
        print(name, results["knet"][name])

    # teacher-student agreement on K-NET
    agree_batches = []
    for lo in range(0, n_knet, BATCH):
        waves = knet.batch(list(range(lo, min(lo + BATCH, n_knet))))
        agree_batches.append(agreement(teacher, student, waves))
    results["knet"]["agreement_mse"] = {
        k: round(float(np.mean([b[k] for b in agree_batches])), 6)
        for k in ("det", "P", "S")}
    results["n_records"] = {"stead": len(test_idx), "knet": n_knet}

    out = "experiments/cross_domain_results.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n=== 2x2 TABLE (saved to {out}) ===")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
