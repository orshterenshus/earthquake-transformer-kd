#!/usr/bin/env bash
# 12-hour autonomous campaign:
#   1. wait for the running flagship_full to finish
#   2. K-NET cross-domain evaluation of the flagship (the current best model)
#   3. run 8 refinement experiments sequentially
# Each step is logged to experiments/campaign.log. A crash never stops the queue.

ENV="/c/Users/Or Shterenshus/.conda/envs/eqt"
PROJ="/c/Users/Or Shterenshus/Desktop/EQ_Project"
export SEISBENCH_CACHE_ROOT="E:\\seisbench"
export PATH="$ENV/Library/bin:$ENV/Library/mingw-w64/bin:$ENV/Scripts:$PATH"
cd "$PROJ"
MASTER="experiments/campaign.log"
FILTER="pkg_resources|UserWarning|WARNING \||oneDNN|rebuild|tensorflow/core|Ignore above|dlerror|Compiled the loaded|cuDNN kernels|ptxas|redzone|TensorFloat"

echo "==== CAMPAIGN STARTED: $(date '+%m-%d %H:%M:%S') ====" | tee -a "$MASTER"

# --- 1. wait for the flagship rerun to finish ---
echo ">>> waiting for flagship_full to finish..." | tee -a "$MASTER"
until grep -q "logged as" experiments/flagship_full/train.log 2>/dev/null; do sleep 120; done
echo ">>> flagship_full done at $(date '+%H:%M:%S')" | tee -a "$MASTER"

# --- 2. K-NET cross-domain eval of the flagship ---
echo ">>> [$(date '+%H:%M:%S')] K-NET cross-domain eval of flagship" | tee -a "$MASTER"
"$ENV/python.exe" -u scripts/eval_knet.py \
    --student experiments/flagship_full/student_model.h5 2>&1 \
    | grep --line-buffered -viE "$FILTER" \
    | tee experiments/flagship_full/knet_eval.log \
    | grep --line-buffered -E "STEAD|K-NET|teacher|student|recall|rate" >> "$MASTER" \
    || echo "!!! K-NET eval FAILED" | tee -a "$MASTER"

# --- 3. refinement queue ---
QUEUE=(enc3 lstm8 lstm32 sigma20 sigma5 win_res2 attn2 resfilt24)
echo ">>> refinement queue: ${QUEUE[*]}" | tee -a "$MASTER"
for NAME in "${QUEUE[@]}"; do
    echo ">>> [$(date '+%H:%M:%S')] starting: $NAME" | tee -a "$MASTER"
    mkdir -p "experiments/$NAME"
    "$ENV/python.exe" -u scripts/train.py --config "config/$NAME.yaml" 2>&1 \
      | grep --line-buffered -viE "$FILTER" \
      | tee "experiments/$NAME/train.log" \
      | grep --line-buffered -E "^epoch|logged as" >> "$MASTER" \
      || echo "!!! $NAME FAILED" | tee -a "$MASTER"
    echo "<<< [$(date '+%H:%M:%S')] finished: $NAME" | tee -a "$MASTER"
done

echo "==== CAMPAIGN QUEUE COMPLETE: $(date '+%H:%M:%S') ====" | tee -a "$MASTER"
