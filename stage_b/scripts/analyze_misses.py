"""Where do the students fail? Two open items from FINDINGS §7.

1. GEOFON detection: #055 detects ~74% of events vs ~95% for #050 and 100% for the
   teacher. Break the misses down by magnitude, distance, depth, SNR, P position and
   threshold.
2. STEAD S picks: which traces carry the large S errors (> 0.5 s) of #055 vs the teacher.

Same traces as eval_crossdomain.py (first 800 of each domain's order; STEAD = test pool).

    python scripts/analyze_misses.py --out experiments/miss_analysis.json
"""
import argparse
import json
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

N, BATCH = 800, 100
STUDENTS = {"#055": "flagship_shiftaug_scratch_500k", "#050": "flagship_final_500k_finetune"}


def col(meta, names):
    for n in names:
        if n in meta.columns:
            return meta[n].to_numpy(dtype=float)
    return np.full(len(meta), np.nan)


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2, dl = np.radians(lat1), np.radians(lat2), np.radians(lon2 - lon1)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def load(cfg, name):
    from kd_framework.data import SeismicData
    c = dict(cfg); c["data"] = dict(cfg["data"])
    c["data"].update(dataset=name, n_train=10, n_val=10, augment_shift=0.0)
    data = SeismicData(c)
    idx = data.test_indices()[:N] if name == "STEAD" else [int(i) for i in data._order[:N]]
    W, YD, YP, YS = [], [], [], []
    for lo in range(0, len(idx), BATCH):
        w, yd, yp, ys = data.batch(idx[lo:lo + BATCH])
        W.append(w); YD.append(yd[..., 0]); YP.append(yp[..., 0]); YS.append(ys[..., 0])
    meta = data.dataset.metadata.iloc[idx].reset_index(drop=True)
    return (*map(np.concatenate, (W, YD, YP, YS)), meta)


def predict(m, W):
    import tensorflow as tf
    D, P, S = [], [], []
    for lo in range(0, len(W), BATCH):
        d, p, s = m(tf.constant(W[lo:lo + BATCH]), training=False)
        D.append(d.numpy()[..., 0]); P.append(p.numpy()[..., 0]); S.append(s.numpy()[..., 0])
    return map(np.concatenate, (D, P, S))


def snr_db(W, p_idx):
    """Energy after P (5 s) over energy before P (5 s), all channels; NaN if P too early."""
    out = np.full(len(W), np.nan)
    for i, p in enumerate(p_idx):
        if p >= 500 and p + 500 <= W.shape[1]:
            pre = np.mean(W[i, p - 500:p] ** 2) + 1e-12
            out[i] = 10 * np.log10(np.mean(W[i, p:p + 500] ** 2) / pre + 1e-12)
    return out


def bins(values, hit, edges, label):
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (values >= lo) & (values < hi)
        if m.sum():
            rows.append({label: f"{lo:g}-{hi:g}", "n": int(m.sum()), "recall": round(float(hit[m].mean()), 3)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/flagship_shiftaug_scratch_500k.yaml")
    ap.add_argument("--out", default="experiments/miss_analysis.json")
    args = ap.parse_args()

    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    from tensorflow.keras.models import load_model
    from kd_framework.teacher import load_teacher

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    models = {"teacher": load_teacher(cfg["teacher"]["model_path"])}
    models.update({k: load_model(f"experiments/{v}/student_model.h5") for k, v in STUDENTS.items()})
    report = {}

    # ---------------- 1. GEOFON detection ----------------
    W, YD, YP, YS, meta = load(cfg, "GEOFON")
    ev = YD.max(1) > 0.5
    peak = {k: next(iter(predict(m, W))).max(1) for k, m in models.items()}
    p_idx = YP.argmax(1)
    feats = {
        "magnitude": col(meta, ["source_magnitude"]),
        "depth_km": col(meta, ["source_depth_km"]),
        "distance_km": haversine_km(col(meta, ["source_latitude_deg"]), col(meta, ["source_longitude_deg"]),
                                    col(meta, ["station_latitude_deg"]), col(meta, ["station_longitude_deg"])),
        "snr_db": snr_db(W, p_idx),
        "p_position_s": p_idx / 100.0,
        "has_s_in_window": (YS.max(1) > 0.5).astype(float),
    }
    g = {"n_events": int(ev.sum())}
    g["recall_by_threshold"] = {k: {str(t): round(float((peak[k][ev] >= t).mean()), 3)
                                    for t in (0.05, 0.1, 0.2, 0.3, 0.5)} for k in models}
    g["median_peak_prob"] = {k: round(float(np.median(peak[k][ev])), 3) for k in models}
    hit = peak["#055"][ev] >= 0.3
    miss = ~hit
    g["#055_misses"] = int(miss.sum())
    g["#055_misses_caught_by_#050"] = int((miss & (peak["#050"][ev] >= 0.3)).sum())
    g["feature_medians_hit_vs_miss"] = {
        f: {"hit": round(float(np.nanmedian(v[ev][hit])), 2), "miss": round(float(np.nanmedian(v[ev][miss])), 2)}
        for f, v in feats.items()}
    edges = {"magnitude": [0, 4, 5, 6, 10], "distance_km": [0, 1000, 3000, 6000, 20000],
             "snr_db": [-50, 3, 6, 10, 20, 100], "p_position_s": [0, 5, 10, 20, 30, 60]}
    g["recall_by_bin"] = {f: {k: bins(feats[f][ev], peak[k][ev] >= 0.3, e, f) for k in models}
                          for f, e in edges.items()}
    report["GEOFON"] = g
    print(json.dumps(g, indent=1), flush=True)

    # ---------------- 2. STEAD S errors ----------------
    W, YD, YP, YS, meta = load(cfg, "STEAD")
    has_s = YS.max(1) > 0.5
    dist = col(meta, ["source_distance_km"]); mag = col(meta, ["source_magnitude"])
    snr = snr_db(W, YP.argmax(1))  # same definition as for GEOFON
    s = {"n_with_s": int(has_s.sum())}
    errs = {}
    for k, m in models.items():
        _, _, S = predict(m, W)
        errs[k] = np.abs(S[has_s].argmax(1) - YS[has_s].argmax(1)) * 10.0
    big = {k: e > 500 for k, e in errs.items()}
    s["n_error_over_500ms"] = {k: int(b.sum()) for k, b in big.items()}
    s["mae_ms"] = {k: round(float(e.mean()), 1) for k, e in errs.items()}
    s["mae_ms_without_over_500ms"] = {k: round(float(e[~big[k]].mean()), 1) for k, e in errs.items()}
    s["share_of_total_error_from_over_500ms"] = {k: round(float(e[big[k]].sum() / e.sum()), 3) for k, e in errs.items()}
    s["#055_big_also_big_for_teacher"] = int((big["#055"] & big["teacher"]).sum())
    for f, v in {"distance_km": dist[has_s], "magnitude": mag[has_s], "snr_db": snr[has_s]}.items():
        s[f"median_{f}"] = {"#055_big": round(float(np.nanmedian(v[big["#055"]])), 1),
                            "#055_ok": round(float(np.nanmedian(v[~big["#055"]])), 1)}
    s["#055_big_by_distance"] = bins(dist[has_s], big["#055"], [0, 20, 50, 100, 200, 400], "distance_km")
    s["teacher_big_by_distance"] = bins(dist[has_s], big["teacher"], [0, 20, 50, 100, 200, 400], "distance_km")
    report["STEAD_S"] = s
    print(json.dumps(s, indent=1), flush=True)

    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
