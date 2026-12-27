"""Data loading and preprocessing.

Wraps any SeisBench dataset (STEAD, Iquique, ...) and converts samples
into the exact format EQTransformer expects:

  waveform : (6000, 3) float32, per-channel standardized
  labels   : detection box, gaussian P spike, gaussian S spike (6000,) each
"""
import numpy as np
from scipy.signal import resample

TARGET_HZ = 100.0


class SeismicData:
    def __init__(self, cfg):
        import seisbench.data as sbd

        d = cfg["data"]
        name = d["dataset"]
        if not hasattr(sbd, name):
            raise ValueError(f"Unknown SeisBench dataset: {name}")
        print(f"Loading SeisBench dataset '{name}' (downloads on first use)...")
        self.dataset = getattr(sbd, name)()
        self.window = d.get("window", 6000)
        self.sigma = d.get("label_sigma", 10)
        self.legacy_squeeze = d.get("legacy_squeeze", False)
        self.augment_shift = float(d.get("augment_shift", 0.0))
        self._aug_rng = np.random.default_rng(d.get("seed", 42) + 1)
        n_total = len(self.dataset)
        self.n_train = min(d["n_train"], n_total - 1)
        self.n_val = min(d["n_val"], max(n_total - self.n_train - 1, 0))
        # Some datasets (e.g. STEAD) are ordered by category (all noise
        # first, then earthquakes) — a sequential split would be degenerate.
        # A seeded permutation gives reproducible, well-mixed splits.
        rng = np.random.default_rng(d.get("seed", 42))
        self._order = rng.permutation(n_total)
        print(f"  {n_total:,} traces available -> "
              f"{self.n_train:,} train / {self.n_val:,} val (seeded shuffle)")

    # ------------------------------------------------------------------
    def _gaussian(self, center):
        if center is None or np.isnan(center) or not (0 <= center < self.window):
            return np.zeros(self.window, dtype=np.float32)
        x = np.arange(self.window)
        return np.exp(-0.5 * ((x - center) / self.sigma) ** 2).astype(np.float32)

    def _detection_box(self, p, s):
        label = np.zeros(self.window, dtype=np.float32)
        if p is None or not (0 <= p < self.window):
            return label
        if s is None:                 # no S pick: the event runs to the window end
            if self.legacy_squeeze:
                return label
            s = self.window
        start = max(0, int(p) - 50)
        end = min(self.window, int(s) + 200)
        label[start:end] = 1.0
        return label

    @staticmethod
    def _to_float(value):
        try:
            v = float(value)
            return None if np.isnan(v) else v
        except (TypeError, ValueError):
            return None

    # ------------------------------------------------------------------
    def sample(self, idx):
        """One (waveform, det, p, s) tuple, EQTransformer-ready."""
        waveform = self.dataset.get_waveforms(int(idx))
        meta = self.dataset.metadata.iloc[int(idx)]
        wave = np.asarray(waveform, dtype=np.float32)     # (3, N) channels-first

        # Pick-column naming varies across datasets:
        #   STEAD: trace_p_... | Iquique/INSTANCE: trace_P_... | ETHZ: trace_P1_/Pg_/Pn_...
        # Try the primary P/S arrival columns in priority order.
        def first_pick(cands):
            for col in cands:
                if col in meta.index:
                    v = self._to_float(meta.get(col))
                    if v is not None:
                        return v
            return None
        p = first_pick(["trace_p_arrival_sample", "trace_P_arrival_sample",
                        "trace_P1_arrival_sample", "trace_Pg_arrival_sample",
                        "trace_Pn_arrival_sample"])
        s = first_pick(["trace_s_arrival_sample", "trace_S_arrival_sample",
                        "trace_S1_arrival_sample", "trace_Sg_arrival_sample",
                        "trace_Sn_arrival_sample"])

        # Bring the trace to 100 Hz (time scale preserved), then cut a
        # 60 s window. Until 2026-12-06 any trace that was not 6000 samples
        # was squeezed/stretched to 6000 here, which changed its time scale
        # (legacy_squeeze=True reproduces that).
        if self.legacy_squeeze:
            scale = wave.shape[1] / self.window
            if wave.shape[1] != self.window:
                wave = resample(wave, self.window, axis=1)
            p = None if p is None else p / scale
            s = None if s is None else s / scale
        else:
            rate = self._to_float(meta.get("trace_sampling_rate_hz")) or TARGET_HZ
            if rate != TARGET_HZ:
                n = int(round(wave.shape[1] * TARGET_HZ / rate))
                wave = resample(wave, n, axis=1)
                p = None if p is None else p * TARGET_HZ / rate
                s = None if s is None else s * TARGET_HZ / rate
            if wave.shape[1] != self.window:
                # Window start: P lands 5-9 s into the window (STEAD's range),
                # chosen deterministically per trace.
                anchor = p if p is not None else s
                if anchor is None:
                    start = 0
                else:
                    lead = 500 + (int(idx) * 7919) % 400
                    start = int(round(anchor)) - lead
                start = max(0, min(start, max(wave.shape[1] - self.window, 0)))
                wave = wave[:, start:start + self.window]
                if wave.shape[1] < self.window:
                    wave = np.pad(wave, ((0, 0), (0, self.window - wave.shape[1])))
                p = None if p is None else p - start
                s = None if s is None else s - start

        for ch in range(wave.shape[0]):
            std = wave[ch].std()
            if std > 0:
                wave[ch] = (wave[ch] - wave[ch].mean()) / std
        wave = wave.T                                     # -> (6000, 3)

        return wave, self._detection_box(p, s), self._gaussian(p), self._gaussian(s)

    def _roll(self, w, d, p, s):
        """Shift augmentation: roll the trace so the arrivals land at an
        arbitrary position (STEAD puts 80% of P picks on a multiple of 100
        samples, which models learn as a position prior). Events stay in one
        piece; noise traces roll freely."""
        if p.max() > 0.5:
            pi = int(p.argmax())
            si = int(s.argmax()) if s.max() > 0.5 else pi + 500
            lo, hi = -(pi - 150), max(self.window - si - 400, 1)
            k = int(self._aug_rng.integers(min(lo, hi - 1), hi))
        else:
            k = int(self._aug_rng.integers(0, self.window))
        return (np.roll(w, k, axis=0), np.roll(d, k), np.roll(p, k), np.roll(s, k))

    def batch(self, indices, augment=False):
        """Stack samples into arrays: waves (B,6000,3), labels 3x (B,6000,1).

        augment=True applies the shift augmentation with probability
        data.augment_shift (training only).

        A few bad traces are tolerated (zero-filled), but if most of a batch
        fails to load — e.g. the data drive disconnected — abort loudly
        instead of silently training on zeros.
        """
        waves, dets, ps, ss = [], [], [], []
        failures = 0
        for i in indices:
            try:
                w, d, p, s = self.sample(i)
                if augment and self._aug_rng.random() < self.augment_shift:
                    w, d, p, s = self._roll(w, d, p, s)
            except Exception:
                failures += 1
                w = np.zeros((self.window, 3), dtype=np.float32)
                d = p = s = np.zeros(self.window, dtype=np.float32)
            waves.append(w); dets.append(d); ps.append(p); ss.append(s)
        if failures > max(1, len(indices) // 4):
            raise RuntimeError(
                f"{failures}/{len(indices)} samples failed to load — data "
                f"source unavailable (drive disconnected?). Aborting run.")
        expand = lambda a: np.expand_dims(np.asarray(a, np.float32), -1)
        return (np.asarray(waves, np.float32),
                expand(dets), expand(ps), expand(ss))

    # ------------------------------------------------------------------
    def train_indices(self):
        return [int(i) for i in self._order[: self.n_train]]

    def val_indices(self):
        return [int(i) for i in
                self._order[self.n_train: self.n_train + self.n_val]]

    def test_indices(self):
        """Held-out test pool: past the largest train+val region used by any
        seed-42 run (500K train + 10K val). Evaluation scripts must draw
        STEAD test samples from here so they never overlap training data."""
        return [int(i) for i in self._order[HELDOUT_START:]]


# Largest n_train + n_val of any seed-42 experiment (flagship_final_500k).
HELDOUT_START = 510_000
