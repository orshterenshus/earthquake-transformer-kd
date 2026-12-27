"""Quick demo: teacher (EQTransformer) vs the submitted student (#055).

Runs both models on a small bundled sample (no dataset download needed),
prints detection and P/S pick accuracy, time per trace, and saves a plot.

    python scripts/demo.py                      # samples/ethz_sample.npz
    python scripts/demo.py --sample samples/stead_sample.npz
"""
import argparse
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
STUDENT = os.path.join(ROOT, "experiments", "flagship_shiftaug_scratch_500k", "student_model.h5")
TEACHER = os.path.join(ROOT, "models", "teacher", "EqT_original_model.h5")


def run(model, waves):
    import tensorflow as tf
    model(tf.constant(waves[:2]), training=False)            # warm-up
    t0 = time.perf_counter()
    det, p, s = model(tf.constant(waves), training=False)
    ms = (time.perf_counter() - t0) * 1000 / len(waves)
    return det.numpy()[..., 0], p.numpy()[..., 0], s.numpy()[..., 0], ms


def report(name, out, det_true, p_true, s_true, params):
    det, p, s, ms = out
    quake = det_true.max(axis=1) > 0.5
    recall = ((det.max(axis=1) >= 0.3) & quake).sum() / quake.sum()
    line = f"{name:<22}{params:>10,}  {ms:7.1f} ms   detection {recall:6.1%}"
    for tag, pred, true in (("P", p, p_true), ("S", s, s_true)):
        has = true.max(axis=1) > 0.5
        err = np.abs(pred[has].argmax(axis=1) - true[has].argmax(axis=1))   # samples, 100 Hz
        line += f"   {tag} within 0.1 s {(err <= 10).mean():6.1%}"
    print(line)


def plot(waves, det_true, p_true, s_true, outs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    i = int(np.argmax(det_true.max(axis=1) > 0.5))
    t = np.arange(waves.shape[1]) / 100.0
    fig, ax = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
    ax[0].plot(t, waves[i, :, 0], lw=0.5, color="k")
    ax[0].set_title("Vertical channel (Z) - sample trace")
    for a, (name, (det, p, s, _)) in zip(ax[1:], outs.items()):
        a.plot(t, det[i], label="detection")
        a.plot(t, p[i], label="P")
        a.plot(t, s[i], label="S")
        for true, c in ((p_true, "C1"), (s_true, "C2")):
            if true[i].max() > 0.5:
                a.axvline(t[true[i].argmax()], color=c, ls="--", lw=1)
        a.set_ylim(0, 1.05); a.set_title(f"{name}  (dashed = analyst picks)")
        a.legend(loc="upper right", fontsize=8)
    ax[-1].set_xlabel("seconds")
    fig.tight_layout(); fig.savefig(path, dpi=120)
    print(f"plot saved: {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default=os.path.join(ROOT, "samples", "ethz_sample.npz"))
    args = ap.parse_args()
    from tensorflow.keras.models import load_model
    from kd_framework.teacher import load_teacher

    d = np.load(args.sample)
    waves = d["waves"].astype(np.float32)
    det_true, p_true, s_true = (d[k].astype(np.float32)[..., 0] for k in ("det", "p", "s"))
    print(f"{len(waves)} traces from {os.path.basename(args.sample)}\n")

    teacher = load_teacher(TEACHER)
    student = load_model(STUDENT, compile=False)
    outs = {"Teacher (EQTransformer)": run(teacher, waves),
            "Student #055": run(student, waves)}
    print(f"{'model':<22}{'params':>10}  time/trace")
    for (name, out), m in zip(outs.items(), (teacher, student)):
        report(name, out, det_true, p_true, s_true, m.count_params())
    plot(waves, det_true, p_true, s_true, outs, os.path.join(ROOT, "demo_output.png"))


if __name__ == "__main__":
    main()
