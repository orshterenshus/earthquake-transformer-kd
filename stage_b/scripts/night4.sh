#!/usr/bin/env bash
ENV="/c/Users/Or Shterenshus/.conda/envs/eqt"
PROJ="/c/Users/Or Shterenshus/Desktop/EQ_Project"
export SEISBENCH_CACHE_ROOT="E:\seisbench"
export PATH="$ENV/Library/bin:$ENV/Library/mingw-w64/bin:$ENV/Scripts:$PATH"
cd "$PROJ"
MASTER="experiments/generalization.log"
FILTER="pkg_resources|UserWarning|WARNING \||oneDNN|rebuild|tensorflow/core|Ignore above|dlerror|Compiled the loaded|cuDNN kernels|ptxas|redzone|TensorFloat"
until grep -q "NIGHT-3 COMPLETE" "$MASTER" 2>/dev/null; do sleep 180; done

# 1. multidomain eval of the no-KD control (does KD transfer generalization?)
echo ">>> [$(date '+%H:%M:%S')] multidomain eval: flagship_v2_nokd" | tee -a "$MASTER"
"$ENV/python.exe" -u scripts/eval_multidomain.py --student experiments/flagship_v2_nokd/student_model.h5 2>&1 \
  | grep --line-buffered -viE "$FILTER" | tee experiments/flagship_v2_nokd/multidomain.log \
  | grep --line-buffered -E "===|COMBINED" >> "$MASTER" || true

# 2. third seed of the winner
NAME=flagship_v2_seed123
echo ">>> [$(date '+%H:%M:%S')] night: training $NAME (3rd seed of winner)" | tee -a "$MASTER"
mkdir -p "experiments/$NAME"
"$ENV/python.exe" -u scripts/train.py --config "config/$NAME.yaml" 2>&1 \
  | grep --line-buffered -viE "$FILTER" | tee "experiments/$NAME/train.log" \
  | grep --line-buffered -E "^epoch|logged as" >> "$MASTER" \
  || echo "!!! $NAME FAILED" | tee -a "$MASTER"
echo "NIGHT-4 COMPLETE — FULL CAMPAIGN DONE" | tee -a "$MASTER"
