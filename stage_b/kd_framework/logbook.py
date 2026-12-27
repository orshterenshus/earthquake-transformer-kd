"""Experiment logbook.

Auto-appends a structured entry to EXPERIMENT_LOG.md after every training
run, so the full history of student variants (architecture -> accuracy /
efficiency) accumulates in one reviewable file. This is the raw material
for the ablation-study chapter of the thesis.
"""
import os
import re
from datetime import datetime

DEFAULT_LOG = "EXPERIMENT_LOG.md"

_HEADER = """# Experiment Log — EQT Knowledge Distillation

Project 26-2-R-3 · every training run is appended here automatically
(by `kd_framework/logbook.py`). Newest entries at the bottom.

Columns legend:
recall = detection recall on val split · MAE = mean |pick error| in ms ·
agreement = MSE between student and teacher output curves (lower = closer).

---
"""


def _hardware():
    try:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices("GPU")
        if gpus:
            details = tf.config.experimental.get_device_details(gpus[0])
            return details.get("device_name", "GPU")
    except Exception:
        pass
    return "CPU"


def _next_number(text):
    numbers = [int(m) for m in re.findall(r"^## \[#(\d+)\]", text, re.M)]
    return (max(numbers) + 1) if numbers else 1


def _fmt(value, pattern="{}"):
    return "—" if value is None else pattern.format(value)


def append_entry(cfg, report, history=None, notes="", log_path=None):
    """Append one experiment entry; creates the log file on first use."""
    log_path = log_path or DEFAULT_LOG
    text = ""
    if os.path.exists(log_path):
        with open(log_path, encoding="utf-8") as f:
            text = f.read()
    else:
        text = _HEADER

    n = _next_number(text)
    s = cfg["student"]
    d = cfg["data"]
    t = cfg["training"]
    teacher, student = report["teacher"], report["student"]
    agree = report.get("teacher_student_agreement_mse", {})
    final_loss = (round(history["loss"][-1], 5)
                  if history and history.get("loss") else None)
    epoch_sec = (round(history["epoch_sec"][-1])
                 if history and history.get("epoch_sec") else None)

    arch = (f"encoder {s['encoder']['filters']} k{s['encoder']['kernels']} · "
            f"res {s['residual_blocks']}x{s['residual_filters']} · "
            f"BiLSTM {s.get('bilstm_units', 0)} · "
            f"attn {s.get('attention_heads', 0)} head(s) · "
            f"bottleneck {s.get('bottleneck_channels', '—')}")

    entry = f"""
## [#{n:03d}] {cfg['experiment_name']} — {datetime.now():%Y-%m-%d %H:%M}

**Dataset:** {d['dataset']} ({d['n_train']:,} train / {d['n_val']:,} val) · **Hardware:** {_hardware()}
**Student:** {arch}
**Training:** {t['epochs']} epoch(s) · batch {d['batch_size']} · lr {t['learning_rate']} · alpha={t['alpha']} · loss_w {t['loss_weights']} · final loss {_fmt(final_loss)} · {_fmt(epoch_sec, '{}s/epoch')}

| Metric | Teacher | Student |
|---|---|---|
| Parameters | {teacher['parameters']:,} | {student['parameters']:,} (**{report['compression_ratio']}x smaller**) |
| File size (MB) | {_fmt(teacher.get('file_mb'))} | {_fmt(student.get('file_mb'))} |
| Latency (ms/trace) | {teacher['per_trace_ms']} | {student['per_trace_ms']} (**{report['speedup']}x faster**) |
| Detection recall | {_fmt(teacher['detection_recall'])} | {_fmt(student['detection_recall'])} |
| P-pick MAE (ms) | {_fmt(teacher['pick_mae_ms'].get('P'))} | {_fmt(student['pick_mae_ms'].get('P'))} |
| S-pick MAE (ms) | {_fmt(teacher['pick_mae_ms'].get('S'))} | {_fmt(student['pick_mae_ms'].get('S'))} |

**Teacher-student agreement MSE:** det {_fmt(agree.get('det'))} · P {_fmt(agree.get('P'))} · S {_fmt(agree.get('S'))}
**Notes:** {notes or '—'}
"""
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(text.rstrip() + "\n" + entry)
    return n
