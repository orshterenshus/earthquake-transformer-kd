"""Multi-domain generalization evaluation.

Runs teacher and student on every available labeled SeisBench dataset
(P/S MAE + detection recall) plus K-NET (detection-only, unlabeled).
Produces the thesis generalization table across geographic domains.

Usage:
    python scripts/eval_multidomain.py --student experiments/<run>/student_model.h5
"""
import argparse
import json
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# labeled SeisBench datasets: (name, domain label)
LABELED = [
    ("STEAD",          "USA (broadband)"),
    ("Iquique",        "Chile"),
    ("ETHZ",           "Switzerland"),
    ("GEOFON",         "Global"),
    ("InstanceCounts", "Italy"),
]
KNET_ROOT = os.environ.get("KNET_ROOT", r"E:\seisbench\knet_extracted\selecteddata\knet\ascii")
DET_THRESHOLD = 0.3
BATCH = 100
N_PER_DOMAIN = 800


def eval_labeled(model_pair, cfg, dataset_name, n):
    """Return per-model detection recall + P/S MAE on a labeled dataset."""
    from kd_framework.data import SeismicData
    from kd_framework import evaluate
    c = dict(cfg)
    c["data"] = dict(cfg["data"]); c["data"]["dataset"] = dataset_name
    c["data"]["n_train"] = 10; c["data"]["n_val"] = 10   # we only want test slice
    try:
        data = SeismicData(c)
    except Exception as e:
        return {"error": str(e)[:120]}
    # STEAD is the training domain: use the held-out pool. Other datasets were
    # never trained on, so any slice of them is a valid test set.
    if dataset_name == "STEAD":
        test_idx = data.test_indices()[:n]
    else:
        test_idx = [int(i) for i in data._order[:n]]
    out = {}
    for tag, model in model_pair:
        rec, mp, ms, tot = 0.0, [], [], 0
        for lo in range(0, len(test_idx), BATCH):
            idx = test_idx[lo:lo + BATCH]
            waves, y_det, y_p, y_s = data.batch(idx)
            r = evaluate.detection_recall(model, waves, y_det, DET_THRESHOLD)
            m = evaluate.pick_mae_ms(model, waves, y_p, y_s)
            if r is not None:
                rec += r * len(idx); tot += len(idx)
            if m["P"] is not None: mp.append(m["P"])
            if m["S"] is not None: ms.append(m["S"])
        out[tag] = {
            "detection_recall": round(rec / max(tot, 1), 4),
            "P_mae_ms": round(float(np.mean(mp)), 1) if mp else None,
            "S_mae_ms": round(float(np.mean(ms)), 1) if ms else None,
        }
    return out


def eval_knet(model_pair, teacher, student, n):
    from kd_framework.knet import KNetData
    import tensorflow as tf
    knet = KNetData(KNET_ROOT)
    n = min(n, len(knet))
    out = {}
    for tag, model in model_pair:
        rates, peaks = [], []
        for lo in range(0, n, BATCH):
            waves = knet.batch(list(range(lo, min(lo + BATCH, n))))
            det, _, _ = model(tf.constant(waves), training=False)
            pk = det.numpy()[..., 0].max(axis=1)
            rates.append((pk >= DET_THRESHOLD).sum()); peaks.append(pk.sum())
        out[tag] = {"detection_rate": round(sum(rates) / n, 4),
                    "mean_peak_prob": round(sum(peaks) / n, 4)}
    # agreement
    ag = []
    for lo in range(0, n, BATCH):
        waves = knet.batch(list(range(lo, min(lo + BATCH, n))))
        t = teacher(tf.constant(waves), training=False)
        s = student(tf.constant(waves), training=False)
        ag.append([float(np.mean((ti.numpy() - si.numpy()) ** 2)) for ti, si in zip(t, s)])
    out["agreement_mse"] = {k: round(float(np.mean([a[i] for a in ag])), 6)
                            for i, k in enumerate(("det", "P", "S"))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--config", default="config/flagship_full.yaml")
    ap.add_argument("--n", type=int, default=N_PER_DOMAIN)
    args = ap.parse_args()

    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    from tensorflow.keras.models import load_model
    from kd_framework.teacher import load_teacher

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    teacher = load_teacher(cfg["teacher"]["model_path"])
    student = load_model(args.student)
    pair = [("teacher", teacher), ("student", student)]
    print(f"teacher {teacher.count_params():,} | student {student.count_params():,}")

    report = {"model": args.student,
              "student_params": int(student.count_params()),
              "domains": {}}
    for name, domain in LABELED:
        print(f"\n=== {name} ({domain}) ===")
        res = eval_labeled(pair, cfg, name, args.n)
        report["domains"][name] = {"domain": domain, "labeled": True, **res}
        print(json.dumps(res, indent=2))

    print("\n=== K-NET (Japan, unlabeled) ===")
    try:
        report["domains"]["K-NET"] = {
            "domain": "Japan (strong-motion)", "labeled": False,
            **eval_knet(pair, teacher, student, args.n)}
        print(json.dumps(report["domains"]["K-NET"], indent=2))
    except Exception as e:
        report["domains"]["K-NET"] = {"error": str(e)[:150]}

    # ---- combined cross-domain summary (macro-average over unseen domains) ----
    unseen = ["Iquique", "ETHZ", "GEOFON", "InstanceCounts"]  # labeled, teacher unseen
    combo = {}
    for tag in ("teacher", "student"):
        for metric in ("P_mae_ms", "S_mae_ms", "detection_recall"):
            vals = [report["domains"][d][tag][metric]
                    for d in unseen
                    if d in report["domains"] and tag in report["domains"][d]
                    and report["domains"][d][tag].get(metric) is not None]
            if vals:
                combo.setdefault(tag, {})[metric] = round(float(np.mean(vals)), 2)
    report["cross_domain_combined"] = combo
    print("\n=== CROSS-DOMAIN COMBINED (macro-avg over unseen labeled domains) ===")
    print(json.dumps(combo, indent=2))

    tag = os.path.basename(os.path.dirname(args.student))
    out = f"experiments/generalization_{tag}.json"
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved generalization table -> {out}")


if __name__ == "__main__":
    main()
