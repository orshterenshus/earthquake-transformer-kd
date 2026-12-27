#!/usr/bin/env bash
# Waits for the day queue, then auto-picks the flagship architecture based
# on combo_att_res1's results and launches the final 100K/20ep flagship run.

ENV="/c/Users/Or Shterenshus/.conda/envs/eqt"
PROJ="/c/Users/Or Shterenshus/Desktop/EQ_Project"
export SEISBENCH_CACHE_ROOT="E:\\seisbench"
export PATH="$ENV/Library/bin:$ENV/Library/mingw-w64/bin:$ENV/Scripts:$PATH"
cd "$PROJ"
MASTER="experiments/day_queue.log"

until grep -q "DAY QUEUE COMPLETE" "$MASTER" 2>/dev/null; do sleep 120; done

# ---- decide flagship architecture from #018's evaluation ----
"$ENV/python.exe" - <<'PY'
import json, yaml, io

with io.open("config/combo_att_res1.yaml", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

use_res1 = False
try:
    with open("experiments/combo_att_res1/evaluation.json") as f:
        r = json.load(f)["student"]["pick_mae_ms"]
    # res_1 survives in the combo only if both picks stayed healthy
    use_res1 = (r["P"] is not None and r["P"] <= 45 and
                r["S"] is not None and r["S"] <= 200)
    print(f"combo_att_res1 results: P={r['P']} S={r['S']} -> use_res1={use_res1}")
except Exception as e:
    print("could not read #018 results, defaulting to res_3:", e)

cfg["experiment_name"] = "flagship_full"
cfg["student"]["residual_blocks"] = 1 if use_res1 else 3
arch = "res_1 (54K)" if use_res1 else "res_3 (67K)"
cfg["data"]["n_train"] = 100000
cfg["data"]["n_val"] = 10000
cfg["training"]["epochs"] = 20
cfg["notes"] = (f"FINAL FLAGSHIP: winning architecture (encoder_4 + attention + LSTM + "
                f"{arch}, auto-selected from #018 results) at 100K/20 epochs. "
                f"This is the final-model candidate for submission and K-NET evaluation.")
with io.open("config/flagship_full.yaml", "w", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
print("flagship config written:", arch)
PY

NAME="flagship_full"
echo ">>> [$(date '+%H:%M:%S')] starting: $NAME (FINAL FLAGSHIP)" | tee -a "$MASTER"
mkdir -p "experiments/$NAME"
"$ENV/python.exe" -u scripts/train.py --config "config/$NAME.yaml" 2>&1 \
  | grep --line-buffered -viE "pkg_resources|UserWarning|WARNING \||oneDNN|rebuild|tensorflow/core|Ignore above|dlerror|Compiled the loaded|cuDNN kernels|ptxas|redzone|TensorFloat" \
  | tee "experiments/$NAME/train.log" \
  | grep --line-buffered -E "^epoch|logged as" >> "$MASTER" \
  || echo "!!! $NAME FAILED" | tee -a "$MASTER"
echo "<<< [$(date '+%H:%M:%S')] finished: $NAME" | tee -a "$MASTER"
echo "FLAGSHIP DONE" | tee -a "$MASTER"
