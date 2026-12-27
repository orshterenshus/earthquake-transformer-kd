"""K-NET data loader — cross-domain evaluation set.

Reads raw K-NET ASCII strong-motion files (.EW / .NS / .UD triplets),
converts them to the exact EQTransformer input format used in training:
(6000, 3) float32, channel order (Z, N, E) — the framework's canonical
order (SeisBench default) — per-channel standardized.

K-NET records have no P/S pick labels, so cross-domain evaluation uses:
  - detection consistency (all records contain a real earthquake)
  - teacher-student output agreement (MSE between probability curves)

File format (NIED K-NET ASCII): 17 header lines, then integer counts in
whitespace-separated rows. Physical units via the header's Scale Factor,
e.g. "7845(gal)/8223790" -> gal = counts * 7845 / 8223790.
"""
import os
import re
from collections import defaultdict

import numpy as np
from scipy.signal import resample

WINDOW = 6000
TARGET_HZ = 100.0


def _parse_ascii(path):
    """Parse one K-NET ASCII component file -> (data_gal, header_dict)."""
    header = {}
    data_lines = []
    with open(path, encoding="ascii", errors="ignore") as f:
        for line in f:
            if re.match(r"^\s*[-\d]", line) and len(header) >= 10:
                data_lines.append(line)
            else:
                # header lines use a fixed 18-character key column
                key = line[:18].strip().rstrip(".")
                value = line[18:].strip()
                if key:
                    header[key] = value

    counts = np.array(" ".join(data_lines).split(), dtype=np.float64)

    # scale factor: "7845(gal)/8223790"
    sf = header.get("Scale Factor", "1(gal)/1")
    m = re.match(r"([\d.]+)\(gal\)/([\d.]+)", sf)
    scale = float(m.group(1)) / float(m.group(2)) if m else 1.0
    data = counts * scale

    # sampling rate: "100Hz"
    hz = header.get("Sampling Freq(Hz)", "100Hz")
    header["_hz"] = float(re.sub(r"[^\d.]", "", hz) or 100)
    return data.astype(np.float32), header


class KNetData:
    """Loads K-NET record triplets and serves EQTransformer-ready batches."""

    def __init__(self, root):
        self.root = root
        # group files by record id (basename without extension)
        groups = defaultdict(dict)
        for name in os.listdir(root):
            base, ext = os.path.splitext(name)
            if ext in (".EW", ".NS", ".UD"):
                groups[base][ext] = os.path.join(root, name)
        # keep only complete triplets
        self.records = sorted(
            base for base, comps in groups.items() if len(comps) == 3)
        self._groups = groups
        print(f"K-NET: {len(self.records)} complete records "
              f"(of {len(groups)} groups) in {root}")

    def __len__(self):
        return len(self.records)

    def sample(self, idx):
        """One record -> (waveform (6000,3), meta dict). Channels: Z, N, E."""
        base = self.records[idx]
        comps = self._groups[base]
        chans = []
        meta = {}
        for ext in (".UD", ".NS", ".EW"):          # -> Z, N, E (canonical)
            data, header = _parse_ascii(comps[ext])
            hz = header["_hz"]
            if hz != TARGET_HZ:                     # resample to 100 Hz
                data = resample(data, int(round(len(data) * TARGET_HZ / hz)))
            # fit to exactly WINDOW samples (K-NET: usually 60s @100Hz already)
            if len(data) >= WINDOW:
                data = data[:WINDOW]
            else:
                data = np.pad(data, (0, WINDOW - len(data)))
            chans.append(data.astype(np.float32))
            meta = header
        wave = np.stack(chans, axis=-1)             # (6000, 3)

        # same per-channel standardization as training
        for ch in range(3):
            std = wave[:, ch].std()
            if std > 0:
                wave[:, ch] = (wave[:, ch] - wave[:, ch].mean()) / std

        return wave, {
            "record": base,
            "station": meta.get("Station Code", ""),
            "magnitude": meta.get("Mag", ""),
            "origin_time": meta.get("Origin Time", ""),
            "max_acc_gal": meta.get("Max. Acc. (gal)", ""),
        }

    def batch(self, indices):
        waves = []
        for i in indices:
            w, _ = self.sample(i)
            waves.append(w)
        return np.asarray(waves, dtype=np.float32)
