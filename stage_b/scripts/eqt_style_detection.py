"""False alarms under EQTransformer's own event rule.

"max(detection curve) >= threshold" can be unfair to EQTransformer, whose picker
(EqT_utils.picker) post-processes the curves: a detection segment must last >= 10
samples, then P/S peaks are matched inside it. This re-scores teacher and student
on the held-out balanced STEAD set (same 800 events / 800 noise as eval_accuracy)
under three event rules of increasing strictness.

    python scripts/eqt_style_detection.py --student experiments/<run>/student_model.h5
"""
import argparse
import json
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

N_EVENTS, N_NOISE, BATCH = 800, 800, 100
PS_THRESHOLD = 0.3


def segments(curve, thr):
    above = np.concatenate([[False], curve >= thr, [False]])
    d = np.diff(above.astype(int))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def peaks(curve, thr):
    """Local maxima at or above thr."""
    c = curve
    return np.where((c[1:-1] >= thr) & (c[1:-1] >= c[:-2]) & (c[1:-1] >= c[2:]))[0] + 1


def is_event(det, p, s, det_thr, rule):
    P, S = peaks(p, PS_THRESHOLD), peaks(s, PS_THRESHOLD)
    for b, e in segments(det, det_thr):
        if e - b < 10:
            continue
        has_p = np.any((P > b - 100) & (P < e))
        has_s = np.any((S > b) & (S < e))
        if rule == "det":
            return True
        if rule == "P|S" and (has_p or has_s):
            return True
        if rule == "P&S" and has_p and has_s:
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--config", default="config/flagship_final_500k.yaml")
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
    rng = np.random.default_rng(999)              # same pool as eval_accuracy
    pool = np.array(data.test_indices())
    ev = rng.permutation(pool[cat[pool] == "earthquake_local"])[:N_EVENTS]
    no = rng.permutation(pool[cat[pool] == "noise"])[:N_NOISE]

    models = {"teacher": load_teacher(cfg["teacher"]["model_path"]),
              "student": load_model(args.student)}
    outs = {}
    for tag, m in models.items():
        for name, idx in (("ev", ev), ("no", no)):
            D, P, S = [], [], []
            for lo in range(0, len(idx), BATCH):
                w, *_ = data.batch([int(i) for i in idx[lo:lo + BATCH]])
                d, p, s = m(tf.constant(w), training=False)
                D.append(d.numpy()[..., 0]); P.append(p.numpy()[..., 0]); S.append(s.numpy()[..., 0])
            outs[(tag, name)] = (np.concatenate(D), np.concatenate(P), np.concatenate(S))

    res = {"student_model": args.student}
    for rule in ("det", "P|S", "P&S"):
        for det_thr in (0.3, 0.5):
            for tag in models:
                score = lambda name: float(np.mean(
                    [is_event(*[a[i] for a in outs[(tag, name)]], det_thr, rule)
                     for i in range(len(outs[(tag, name)][0]))]))
                res[f"{rule}|{det_thr}|{tag}"] = {"recall": round(score("ev"), 4),
                                                  "false_alarm": round(score("no"), 4)}
                print(f"rule={rule} det_thr={det_thr} {tag}: {res[f'{rule}|{det_thr}|{tag}']}")

    run = os.path.basename(os.path.dirname(args.student))
    out = f"experiments/eqt_style_detection_{run}.json"
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
