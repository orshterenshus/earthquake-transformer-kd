"""Post-training quantization — extra 'free' compression for edge.

Converts the final student to TFLite in float32 / float16 / int8 and reports
file size and accuracy (P/S MAE + detection recall) at each precision, so the
edge-deployment story extends from 6.16x (params) to the on-disk footprint.

Usage:
    python scripts/quantize.py --student experiments/<run>/student_model.h5
"""
import argparse
import json
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

N_EVAL = 400
SAMPLE_MS = 10.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--config", default="config/flagship_v2_res2.yaml")
    args = ap.parse_args()

    import tensorflow as tf
    from tensorflow.keras.models import load_model
    from kd_framework.data import SeismicData

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    c = dict(cfg); c["data"] = dict(cfg["data"]); c["data"]["n_train"] = 10; c["data"]["n_val"] = 10
    data = SeismicData(c)
    idx = data.test_indices()[:N_EVAL]   # held out — never seen in training
    waves, y_det, y_p, y_s = data.batch(idx)

    student = load_model(args.student)
    outdir = os.path.dirname(args.student)
    report = {"student_model": args.student,
              "keras_h5_mb": round(os.path.getsize(args.student) / 1024 / 1024, 3),
              "variants": {}}

    def rep_data():
        for i in range(0, min(100, len(waves))):
            yield [waves[i:i + 1].astype(np.float32)]

    def tflite_metrics(tflite_path, waves):
        interp = tf.lite.Interpreter(model_path=tflite_path)
        interp.allocate_tensors()
        inp = interp.get_input_details()[0]
        outs = interp.get_output_details()
        # order of outputs may vary; identify by shape (all (1,6000,1)) -> use names
        det_i, p_i, s_i = [o["index"] for o in outs]  # detector, picker_P, picker_S order
        p_err, s_err, det_hits, det_tot = [], [], 0, 0
        for n in range(len(waves)):
            x = waves[n:n + 1].astype(inp["dtype"]) if inp["dtype"] == np.float32 \
                else waves[n:n + 1].astype(np.float32)
            interp.set_tensor(inp["index"], waves[n:n + 1].astype(inp["dtype"])
                              if inp["dtype"] != np.int8 else
                              (waves[n:n + 1] / inp["quantization"][0] + inp["quantization"][1]).astype(np.int8))
            interp.invoke()
            det = interp.get_tensor(det_i)[0, :, 0]
            pp = interp.get_tensor(p_i)[0, :, 0]
            ss = interp.get_tensor(s_i)[0, :, 0]
            if y_det[n, :, 0].max() > 0.5:
                det_tot += 1
                if det.max() >= 0.3:
                    det_hits += 1
            if y_p[n, :, 0].max() > 0.5:
                p_err.append(abs(pp.argmax() - y_p[n, :, 0].argmax()) * SAMPLE_MS)
            if y_s[n, :, 0].max() > 0.5:
                s_err.append(abs(ss.argmax() - y_s[n, :, 0].argmax()) * SAMPLE_MS)
        return {"P_mae_ms": round(float(np.mean(p_err)), 1) if p_err else None,
                "S_mae_ms": round(float(np.mean(s_err)), 1) if s_err else None,
                "detection_recall": round(det_hits / max(det_tot, 1), 4)}

    # LSTM requires Select-TF ops + non-lowered tensor lists in TFLite
    def make_converter():
        cv = tf.lite.TFLiteConverter.from_keras_model(student)
        cv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS,
                                        tf.lite.OpsSet.SELECT_TF_OPS]
        cv._experimental_lower_tensor_list_ops = False
        return cv

    conv_base = make_converter()

    # float32
    conv_base.optimizations = []
    tfl = conv_base.convert()
    path = os.path.join(outdir, "student_fp32.tflite"); open(path, "wb").write(tfl)
    report["variants"]["fp32"] = {"mb": round(len(tfl) / 1024 / 1024, 3), **tflite_metrics(path, waves)}

    # float16
    c16 = make_converter()
    c16.optimizations = [tf.lite.Optimize.DEFAULT]
    c16.target_spec.supported_types = [tf.float16]
    tfl16 = c16.convert()
    path16 = os.path.join(outdir, "student_fp16.tflite"); open(path16, "wb").write(tfl16)
    report["variants"]["fp16"] = {"mb": round(len(tfl16) / 1024 / 1024, 3), **tflite_metrics(path16, waves)}

    # int8 (dynamic-range — weights int8)
    c8 = make_converter()
    c8.optimizations = [tf.lite.Optimize.DEFAULT]
    tfl8 = c8.convert()
    path8 = os.path.join(outdir, "student_int8dyn.tflite"); open(path8, "wb").write(tfl8)
    report["variants"]["int8_dynamic"] = {"mb": round(len(tfl8) / 1024 / 1024, 3), **tflite_metrics(path8, waves)}

    out = os.path.join("experiments", f"quantization_{os.path.basename(outdir)}.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
