#!/usr/bin/env bash
# Final campaign sequence:
#   1. enc3_res2 screening run (most-compressed best-of-both candidate)
#   2. flagship_v2_res2 at full scale (100K/20ep) — validate the top candidate
#   3. K-NET cross-domain eval of the v2 flagship
ENV="/c/Users/Or Shterenshus/.conda/envs/eqt"
PROJ="/c/Users/Or Shterenshus/Desktop/EQ_Project"
export SEISBENCH_CACHE_ROOT="E:\\seisbench"
export PATH="$ENV/Library/bin:$ENV/Library/mingw-w64/bin:$ENV/Scripts:$PATH"
cd "$PROJ"
MASTER="experiments/campaign.log"
FILTER="pkg_resources|UserWarning|WARNING \||oneDNN|rebuild|tensorflow/core|Ignore above|dlerror|Compiled the loaded|cuDNN kernels|ptxas|redzone|TensorFloat"

run () {  # $1 = config name
  local NAME="$1"
  echo ">>> [$(date '+%H:%M:%S')] starting: $NAME" | tee -a "$MASTER"
  mkdir -p "experiments/$NAME"
  "$ENV/python.exe" -u scripts/train.py --config "config/$NAME.yaml" 2>&1 \
    | grep --line-buffered -viE "$FILTER" \
    | tee "experiments/$NAME/train.log" \
    | grep --line-buffered -E "^epoch|logged as" >> "$MASTER" \
    || echo "!!! $NAME FAILED" | tee -a "$MASTER"
  echo "<<< [$(date '+%H:%M:%S')] finished: $NAME" | tee -a "$MASTER"
}

echo "==== FINAL SEQUENCE STARTED: $(date '+%m-%d %H:%M:%S') ====" | tee -a "$MASTER"
run enc3_res2
run flagship_v2_res2

echo ">>> [$(date '+%H:%M:%S')] K-NET eval of flagship_v2_res2" | tee -a "$MASTER"
"$ENV/python.exe" -u scripts/eval_knet.py \
    --student experiments/flagship_v2_res2/student_model.h5 2>&1 \
  | grep --line-buffered -viE "$FILTER" \
  | tee experiments/flagship_v2_res2/knet_eval.log \
  | grep --line-buffered -E "STEAD|K-NET|teacher|student|recall|rate" >> "$MASTER" \
  || echo "!!! v2 K-NET eval FAILED" | tee -a "$MASTER"

# save the v2 cross-domain results under a distinct name
cp experiments/cross_domain_results.json experiments/cross_domain_v2_res2.json 2>/dev/null
echo "==== FINAL SEQUENCE COMPLETE: $(date '+%H:%M:%S') ====" | tee -a "$MASTER"
