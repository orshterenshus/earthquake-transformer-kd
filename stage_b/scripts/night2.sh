#!/usr/bin/env bash
ENV="/c/Users/Or Shterenshus/.conda/envs/eqt"
PROJ="/c/Users/Or Shterenshus/Desktop/EQ_Project"
export SEISBENCH_CACHE_ROOT="E:\seisbench"
export PATH="$ENV/Library/bin:$ENV/Library/mingw-w64/bin:$ENV/Scripts:$PATH"
cd "$PROJ"
MASTER="experiments/generalization.log"
FILTER="pkg_resources|UserWarning|WARNING \||oneDNN|rebuild|tensorflow/core|Ignore above|dlerror|Compiled the loaded|cuDNN kernels|ptxas|redzone|TensorFloat"
# wait for the generalization campaign (v3 eval) to finish
until grep -q "GENERALIZATION CAMPAIGN COMPLETE" "$MASTER" 2>/dev/null; do sleep 120; done
NAME=flagship_v2_seed7
echo ">>> [$(date '+%H:%M:%S')] night: training $NAME (winner reliability repeat)" | tee -a "$MASTER"
mkdir -p "experiments/$NAME"
"$ENV/python.exe" -u scripts/train.py --config "config/$NAME.yaml" 2>&1 \
  | grep --line-buffered -viE "$FILTER" | tee "experiments/$NAME/train.log" \
  | grep --line-buffered -E "^epoch|logged as" >> "$MASTER" \
  || echo "!!! $NAME FAILED" | tee -a "$MASTER"
echo "<<< [$(date '+%H:%M:%S')] finished: $NAME" | tee -a "$MASTER"
# multi-domain eval of the repeat, too
"$ENV/python.exe" -u scripts/eval_multidomain.py --student "experiments/$NAME/student_model.h5" 2>&1 \
  | grep --line-buffered -viE "$FILTER" | tee "experiments/$NAME/multidomain.log" \
  | grep --line-buffered -E "===|COMBINED" >> "$MASTER" || true
echo "NIGHT-2 COMPLETE" | tee -a "$MASTER"
