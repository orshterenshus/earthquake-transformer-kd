"""Train a student model via Knowledge Distillation.

Usage (from the EQ_Project folder, inside the `eqt` environment):

    python scripts/train.py --config config/default.yaml
"""
import argparse
import json
import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kd_framework.student import build_student            # noqa: E402
from kd_framework.teacher import load_teacher             # noqa: E402
from kd_framework.data import SeismicData                 # noqa: E402
from kd_framework.distiller import Distiller              # noqa: E402
from kd_framework import evaluate, logbook                # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    import tensorflow as tf
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)

    print("=== 1/4 Loading teacher ===")
    teacher = load_teacher(cfg["teacher"]["model_path"],
                           cfg["teacher"].get("repo_path"))
    print(f"teacher parameters: {teacher.count_params():,} (frozen)")

    print("=== 2/4 Building student ===")
    student = build_student(cfg)
    init_from = cfg["training"].get("init_from")
    if init_from:                       # fine-tune: start from a trained student
        student.load_weights(init_from)
        print(f"initialized student weights from {init_from}")
    ratio = teacher.count_params() / student.count_params()
    print(f"student parameters: {student.count_params():,} "
          f"({ratio:.1f}x smaller)")

    print("=== 3/4 Loading data ===")
    data = SeismicData(cfg)

    print("=== 4/4 KD training ===")
    history = Distiller(teacher, student, data, cfg).train()

    out_dir = os.path.join(cfg["output"]["dir"], cfg["experiment_name"])
    report = evaluate.compare(
        teacher, student, data, cfg,
        teacher_path=cfg["teacher"]["model_path"],
        student_path=os.path.join(out_dir, "student_model.h5"))
    report_path = os.path.join(out_dir, "evaluation.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    entry = logbook.append_entry(cfg, report, history,
                                 notes=cfg.get("notes", ""))
    print("\n=== RESULTS ===")
    print(json.dumps(report, indent=2))
    print(f"\nfull report -> {report_path}")
    print(f"logged as experiment #{entry:03d} in EXPERIMENT_LOG.md")


if __name__ == "__main__":
    main()
