"""Evaluation: accuracy and computational efficiency, teacher vs student.

Metrics
-------
Accuracy   : detection recall, P/S pick MAE (ms), teacher-student agreement
Efficiency : parameter count, file size, inference latency
"""
import os
import time

import numpy as np
import tensorflow as tf

SAMPLE_MS = 10.0  # 100 Hz -> 1 sample = 10 ms


def model_stats(model, path=None):
    stats = {"parameters": int(model.count_params())}
    if path and os.path.exists(path):
        stats["file_mb"] = round(os.path.getsize(path) / 1024 / 1024, 2)
    return stats


def latency(model, batch, runs=5):
    """Median seconds per full batch + per single trace."""
    data = tf.constant(batch)
    model(data[:2], training=False)                    # warm-up
    times = []
    for _ in range(runs):
        start = time.time()
        model(data, training=False)
        times.append(time.time() - start)
    med = float(np.median(times))
    return {"batch_sec": round(med, 4),
            "per_trace_ms": round(med / len(batch) * 1000, 3)}


def detection_recall(model, waves, y_det, threshold=0.3):
    """Fraction of true events whose detection curve exceeds threshold."""
    det, _, _ = model(tf.constant(waves), training=False)
    det = det.numpy()[..., 0]
    truth = y_det[..., 0].max(axis=1) > 0.5
    if truth.sum() == 0:
        return None
    hits = (det.max(axis=1) >= threshold) & truth
    return round(float(hits.sum() / truth.sum()), 4)


def pick_mae_ms(model, waves, y_p, y_s):
    """Mean absolute error of P/S picks (argmax vs label argmax), in ms."""
    _, p_out, s_out = model(tf.constant(waves), training=False)
    result = {}
    for name, pred, label in (("P", p_out.numpy()[..., 0], y_p[..., 0]),
                              ("S", s_out.numpy()[..., 0], y_s[..., 0])):
        mask = label.max(axis=1) > 0.5          # traces that have this pick
        if mask.sum() == 0:
            result[name] = None
            continue
        err = np.abs(pred[mask].argmax(axis=1) - label[mask].argmax(axis=1))
        result[name] = round(float(err.mean() * SAMPLE_MS), 1)
    return result


def agreement_mse(teacher, student, waves):
    """How closely the student's curves match the teacher's (lower = closer)."""
    t = teacher(tf.constant(waves), training=False)
    s = student(tf.constant(waves), training=False)
    return {name: round(float(np.mean((ti.numpy() - si.numpy()) ** 2)), 6)
            for name, ti, si in zip(("det", "P", "S"), t, s)}


def compare(teacher, student, data, cfg,
            teacher_path=None, student_path=None):
    """Run the full comparison on the validation split; returns a dict."""
    e = cfg["evaluation"]
    idx = data.val_indices()[: e.get("latency_batch", 100)]
    waves, y_det, y_p, y_s = data.batch(idx)

    report = {}
    for name, model, path in (("teacher", teacher, teacher_path),
                              ("student", student, student_path)):
        report[name] = model_stats(model, path)
        report[name].update(latency(model, waves, e.get("latency_runs", 5)))
        report[name]["detection_recall"] = detection_recall(
            model, waves, y_det, e.get("detection_threshold", 0.3))
        report[name]["pick_mae_ms"] = pick_mae_ms(model, waves, y_p, y_s)

    report["compression_ratio"] = round(
        report["teacher"]["parameters"] / report["student"]["parameters"], 2)
    report["speedup"] = round(
        report["teacher"]["per_trace_ms"] / report["student"]["per_trace_ms"], 2)
    report["teacher_student_agreement_mse"] = agreement_mse(
        teacher, student, waves)
    return report
